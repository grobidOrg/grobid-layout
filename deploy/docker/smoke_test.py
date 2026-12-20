"""Checks a running layout service end to end, with nothing but the Python standard library:

    python deploy/docker/smoke_test.py --url http://localhost:8080 [--model PP-DocLayoutV3]

It waits for the model to be loaded (/ready), sends a PDF made on the spot, of two pages, the
first with a dark block and the second blank, and checks that the service finds the block where
it is, with the model named if one is. This is what the continuous integration runs against
the Docker images, for each of their models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PAGE = (595, 842)
#: the block of the first page, in points from the upper-left corner: x, y, width, height
BLOCK = (100, 250, 400, 300)


def make_pdf() -> bytes:
    """A PDF of two pages: a dark block on the first, nothing on the second."""
    width, height = PAGE
    x, y, w, h = BLOCK
    # PDF coordinates start at the lower-left corner
    drawing = f"0.15 g {x} {height - y - h} {w} {h} re f".encode()
    page = "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {} {}] {}>>"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
        page.format(width, height, "/Contents 5 0 R ").encode(),
        page.format(width, height, "").encode(),
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(drawing), drawing),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def wait_until_ready(url: str, timeout: float) -> dict:
    """The answer of /ready, once it is a 200."""
    deadline = time.monotonic() + timeout
    last = "no answer"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/ready", timeout=10) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read(300).decode(errors='replace')}"
        except (OSError, ValueError) as e:
            last = str(e)
        time.sleep(2)
    raise SystemExit(f"The service at {url} was not ready after {timeout:g} s: {last}")


def process(url: str, pdf: bytes, query: str, timeout: float) -> dict:
    """The answer of /process for the PDF."""
    boundary = "----grobid-layout-smoke-test"
    body = (
        (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="smoke.pdf"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode()
        + pdf
        + f"\r\n--{boundary}--\r\n".encode()
    )
    request = urllib.request.Request(
        f"{url}/process{'?' + query if query else ''}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"/process answered {e.code}: {e.read(1000).decode(errors='replace')}") from e


def covers_the_block(element: dict) -> bool:
    """Whether the element is on the first page, on most of the block and little else."""
    x, y, w, h = BLOCK
    left, top = max(x, element["x"]), max(y, element["y"])
    right = min(x + w, element["x"] + element["width"])
    bottom = min(y + h, element["y"] + element["height"])
    common = max(0, right - left) * max(0, bottom - top)
    union = w * h + element["width"] * element["height"] - common
    return element["page"] == 1 and common / union > 0.8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8080", help="base URL of the service")
    parser.add_argument("--model", default="", help="the model the service is expected to run")
    parser.add_argument("--timeout", type=float, default=300, help="seconds given to each step")
    args = parser.parse_args()
    url = args.url.rstrip("/")

    ready = wait_until_ready(url, args.timeout)
    print(f"ready: {ready.get('model')} on {', '.join(ready.get('devices') or [])}", flush=True)
    if args.model and ready.get("model") != args.model:
        raise SystemExit(f"The service runs {ready.get('model')}, not {args.model}")

    pdf = make_pdf()
    begin = time.monotonic()
    regions = process(url, pdf, "merge_captions=false&scores=true", args.timeout)
    print(f"regions in {time.monotonic() - begin:.1f} s: {json.dumps(regions['elements'])}", flush=True)
    if regions["num_pages"] != 2:
        raise SystemExit(f"Expected 2 pages, got {regions['num_pages']}")
    if not any(covers_the_block(element) for element in regions["elements"]):
        raise SystemExit(f"No region on the block {BLOCK} of page 1")

    # the answer GROBID asks for: the typed areas
    areas = process(url, pdf, "", args.timeout)
    print(f"typed areas: {json.dumps(areas['elements'])}", flush=True)
    if areas["num_pages"] != 2 or not isinstance(areas["elements"], list):
        raise SystemExit(f"Unexpected answer: {json.dumps(areas)[:500]}")

    # the page of the service and the PDF viewer it needs: files of the package, not Python
    for path in ("/ui/", "/ui/viewer.js", "/ui/vendor/pdfjs/pdf.worker.min.mjs"):
        try:
            with urllib.request.urlopen(f"{url}{path}", timeout=args.timeout) as response:
                size = len(response.read())
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{path} answered {e.code}: the page is not in this installation") from e
        if not size:
            raise SystemExit(f"{path} is empty")
    print("page: /ui/ is served")
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
