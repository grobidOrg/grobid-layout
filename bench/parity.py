"""Check that the service gives the boxes of the pipeline the layout model was evaluated with.

Three steps, the first one in the Python environment of the Paddle pipeline (lm-inference),
the others in the environment of this project:

  # 1. the reference: PaddleOCR's LayoutDetection on pages rendered by pdf2image, as
  #    lm-inference local/paddle_inference.py runs it
  /path/to/lm-inference/.venv-paddle/bin/python bench/parity.py reference \
      --lm-inference /path/to/lm-inference --pdfs PDF_DIR --out REF_DIR --limit 50

  # 2. the raw boxes of this service against the reference
  uv run python bench/parity.py boxes --pdfs PDF_DIR --ref REF_DIR --model-dir MODEL_DIR

  # 3. the typed areas of this service against those the pipeline sent to GROBID
  #    (lm-inference local/caption_merging.py --strategy grouping)
  uv run python bench/parity.py areas --pdfs PDF_DIR --ref MASKS_DIR --model-dir MODEL_DIR

A reference file is <name of the PDF>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path


def pdf_files(directory: str, limit: int, names: Path | None = None) -> list[Path]:
    files = sorted(Path(directory).glob("*.pdf"))
    if names is not None:
        wanted = {p.stem for p in names.glob("*.json")}
        files = [f for f in files if f.stem in wanted]
    return files[:limit] if limit > 0 else files


# -- 1. reference, in the Paddle environment


def reference(args) -> int:
    sys.path.insert(0, args.lm_inference)
    from local.paddle_inference import PaddleDocumentProcessor  # noqa: PLC0415

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    processor = PaddleDocumentProcessor(model_name=args.model, dpi=args.dpi, preload_model=True)
    files = pdf_files(args.pdfs, args.limit)
    begin = time.perf_counter()
    pages = 0
    for n, pdf in enumerate(files, 1):
        target = out / f"{pdf.stem}.json"
        if target.exists():
            continue
        with tempfile.TemporaryDirectory(prefix="parity-") as tmp:
            result = processor.process_document(str(pdf), tmp)
            if not result.get("success"):
                print(f"FAILED {pdf.name}: {result.get('error')}", flush=True)
                continue
            boxes = []
            for res in sorted(Path(result["output_dir"]).glob("res_*.json"), key=lambda p: int(p.stem[4:])):
                page = int(res.stem[4:]) + 1
                for box in json.loads(res.read_text())["boxes"]:
                    x1, y1, x2, y2 = box["coordinate"]
                    boxes.append(
                        {
                            "page": page,
                            "type": box["label"],
                            "score": box["score"],
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        }
                    )
        pages += result["num_pages"]
        target.write_text(json.dumps({"num_pages": result["num_pages"], "boxes": boxes}))
        print(f"[{n}/{len(files)}] {pdf.name}: {result['num_pages']} pages, {len(boxes)} boxes", flush=True)
    elapsed = time.perf_counter() - begin
    print(f"{pages} pages in {elapsed:.0f} s ({pages / elapsed:.2f} pages/s)" if pages else "nothing to do")
    return 0


# -- 2 and 3, in the environment of the service


async def detect(files: list[Path], args, merge_captions: bool) -> dict[str, tuple[int, list[dict]]]:
    from grobid_layout.config import Settings  # noqa: PLC0415
    from grobid_layout.engine import LayoutEngine  # noqa: PLC0415

    settings = Settings.from_env()
    settings.model_dir = args.model_dir
    settings.device = args.device
    settings.dpi = args.dpi
    engine = LayoutEngine(settings)
    await engine.start()
    results: dict[str, tuple[int, list[dict]]] = {}
    begin = time.perf_counter()
    try:
        slots = asyncio.Semaphore(args.concurrency)

        async def one(pdf: Path):
            async with slots:
                try:
                    document = await engine.process(pdf)
                except Exception as e:
                    print(f"FAILED {pdf.name}: {e}", flush=True)
                    return
                elements = document.typed_areas() if merge_captions else document.regions
                results[pdf.stem] = (document.num_pages, elements)

        await asyncio.gather(*(one(pdf) for pdf in files))
    finally:
        await engine.stop()
    elapsed = time.perf_counter() - begin
    pages = sum(n for n, _ in results.values())
    print(f"{len(results)} documents, {pages} pages in {elapsed:.0f} s ({pages / elapsed:.2f} pages/s)")
    return results


def boxes(args) -> int:
    """Raw boxes against the reference: same boxes means the same label on the same whole
    points, which is the precision of what the pipeline hands over to the caption merging."""
    ref_dir = Path(args.ref)
    files = pdf_files(args.pdfs, args.limit, ref_dir)
    results = asyncio.run(detect(files, args, merge_captions=False))

    def key(page, label, x1, y1, x2, y2):
        return (page, label, int(x1), int(y1), int(x2 - x1), int(y2 - y1))

    documents = identical = total_ref = total_ours = common = 0
    worst = 0.0
    different = []
    for pdf in files:
        if pdf.stem not in results:
            continue
        ref = json.loads((ref_dir / f"{pdf.stem}.json").read_text())
        num_pages, regions = results[pdf.stem]
        ref_boxes = Counter(
            key(b["page"], b["type"], b["x1"], b["y1"], b["x2"], b["y2"]) for b in ref["boxes"]
        )
        our_boxes = Counter(
            key(r["page"], r["type"], r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"])
            for r in regions
        )
        documents += 1
        total_ref += sum(ref_boxes.values())
        total_ours += sum(our_boxes.values())
        shared = sum((ref_boxes & our_boxes).values())
        common += shared
        worst = max(worst, max_shift(ref["boxes"], regions))
        if ref_boxes == our_boxes and num_pages == ref["num_pages"]:
            identical += 1
        else:
            only_ref = sorted((ref_boxes - our_boxes).elements())
            only_ours = sorted((our_boxes - ref_boxes).elements())
            different.append((pdf.name, only_ref, only_ours))
    print(f"documents compared: {documents}, with the same boxes: {identical}")
    print(f"boxes: reference {total_ref}, service {total_ours}, identical {common}")
    print(f"largest shift of a matched box: {worst:.4f} px")
    for name, only_ref, only_ours in different[: args.show]:
        print(f"\n{name}\n  only in the reference: {only_ref}\n  only in the service:   {only_ours}")
    return 0 if documents and identical == documents else 1


def max_shift(ref_boxes: list[dict], regions: list[dict]) -> float:
    """Largest coordinate difference between each reference box and the nearest box of the
    service with its label on its page, among those less than 2 pixels away."""
    worst = 0.0
    by_key: dict[tuple, list[tuple]] = {}
    for r in regions:
        by_key.setdefault((r["page"], r["type"]), []).append(
            (r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"])
        )
    for b in ref_boxes:
        candidates = by_key.get((b["page"], b["type"]), [])
        shifts = [
            max(abs(b["x1"] - c[0]), abs(b["y1"] - c[1]), abs(b["x2"] - c[2]), abs(b["y2"] - c[3]))
            for c in candidates
        ]
        near = [s for s in shifts if s < 2]
        if near:
            worst = max(worst, min(near))
    return worst


def areas(args) -> int:
    """Typed areas against the mask files of the evaluated pipeline. The figure and table
    areas must be the same; a paratext area of the pipeline must be covered by one of the
    service, which joins those on the same line."""
    ref_dir = Path(args.ref)
    files = pdf_files(args.pdfs, args.limit, ref_dir)
    results = asyncio.run(detect(files, args, merge_captions=True))

    def describe(a):
        return (a["page"], a["type"], a["x"], a["y"], a["width"], a["height"])

    def covered(inner, outers):
        return any(
            o["page"] == inner["page"]
            and o["x"] <= inner["x"]
            and o["y"] <= inner["y"]
            and o["x"] + o["width"] >= inner["x"] + inner["width"]
            and o["y"] + o["height"] >= inner["y"] + inner["height"]
            for o in outers
        )

    documents = same_objects = same_paratext = 0
    ref_objects = our_objects = common_objects = 0
    different = []
    for pdf in files:
        if pdf.stem not in results:
            continue
        ref = json.loads((ref_dir / f"{pdf.stem}.json").read_text())
        ref = ref.get("elements", ref) if isinstance(ref, dict) else ref
        ours = results[pdf.stem][1]
        documents += 1
        ref_obj = Counter(describe(a) for a in ref if a["type"] in ("figure", "table"))
        our_obj = Counter(describe(a) for a in ours if a["type"] in ("figure", "table"))
        ref_objects += sum(ref_obj.values())
        our_objects += sum(our_obj.values())
        common_objects += sum((ref_obj & our_obj).values())
        if ref_obj == our_obj:
            same_objects += 1
        else:
            different.append(
                (pdf.name, sorted((ref_obj - our_obj).elements()), sorted((our_obj - ref_obj).elements()))
            )
        our_paratext = [a for a in ours if a["type"] == "paratext"]
        if all(covered(a, our_paratext) for a in ref if a["type"] in ("paratext", "ignore")):
            same_paratext += 1
    print(f"documents compared: {documents}")
    print(f"  same figure and table areas: {same_objects}")
    print(f"  pipeline paratext all covered: {same_paratext}")
    print(
        f"figure and table areas: pipeline {ref_objects}, service {our_objects}, identical {common_objects}"
    )
    for name, only_ref, only_ours in different[: args.show]:
        print(f"\n{name}\n  only in the pipeline: {only_ref}\n  only in the service:  {only_ours}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("reference", help="boxes of the Paddle pipeline (run in its environment)")
    p.add_argument("--lm-inference", required=True, help="checkout of lm-inference")
    p.add_argument("--pdfs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="PP-DocLayout-L")
    p.add_argument("--dpi", type=int, default=72)
    p.add_argument("--limit", type=int, default=50)
    p.set_defaults(run=reference)

    for name, run, what in (
        ("boxes", boxes, "directory written by `reference`"),
        ("areas", areas, "directory of the typed areas of the pipeline"),
    ):
        p = sub.add_parser(name, help=run.__doc__.splitlines()[0])
        p.add_argument("--pdfs", required=True)
        p.add_argument("--ref", required=True, help=what)
        p.add_argument("--model-dir", required=True)
        p.add_argument("--device", default="cpu")
        p.add_argument("--dpi", type=int, default=72)
        p.add_argument("--limit", type=int, default=0, help="0 for every PDF with a reference")
        p.add_argument("--concurrency", type=int, default=8)
        p.add_argument("--show", type=int, default=10, help="differing documents to print")
        p.set_defaults(run=run)

    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
