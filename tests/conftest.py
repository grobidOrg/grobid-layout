"""What the tests of the engine and of the service share: PDF files made on the spot and a
model that needs no weights."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from grobid_layout.config import Settings
from grobid_layout.model import PreparedPage

needs_poppler = pytest.mark.skipif(
    shutil.which("pdftoppm") is None or shutil.which("pdfinfo") is None,
    reason="poppler (pdftoppm, pdfinfo) is not installed",
)

PAGE_HEIGHT = 300


def make_pdf(path: Path, widths: list[int]) -> Path:
    """A PDF with one blank page per width, in points: a page is told from the others by its
    width, which is how the tests follow it through the service."""
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [{}] /Count {} >>".format(
            " ".join(f"{3 + i} 0 R" for i in range(len(widths))), len(widths)
        ),
    ]
    objects += [f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {PAGE_HEIGHT}] >>" for w in widths]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


class FakeModel:
    """Stands for LayoutModel: every page gets one "image" box of its own size, so that a
    region tells which page it comes from, and a "text" box whose score is too low to be kept.
    The batches are recorded."""

    def __init__(self, device: str = "cpu", delay: float = 0.0, fail: bool = False, gpus: int = 0):
        self.device = device
        self.replicas = max(1, gpus)
        self.device_names = [f"{device}:{gpu}" for gpu in range(gpus)] or [device]
        #: the session each batch was run on
        self.batch_replicas: list[int] = []
        self.providers = ["FakeExecutionProvider"]
        self.config = SimpleNamespace(name="fake-layout", labels=("text", "image"))
        self.delay = delay
        self.fail = fail
        self.batches: list[list[int]] = []
        self._lock = threading.Lock()

    def prepare(self, bgr: np.ndarray) -> PreparedPage:
        height, width = bgr.shape[:2]
        return PreparedPage(np.zeros((2, 2, 3), dtype=np.uint8), width, height)

    def run(self, pages, replica: int = 0) -> list[np.ndarray]:
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.batches.append([page.width for page in pages])
            self.batch_replicas.append(replica)
        if self.fail:
            raise RuntimeError("the model broke")
        return [
            np.asarray([[1, 0.9, 0, 0, page.width, page.height], [0, 0.1, 10, 20, 40, 60]], dtype=np.float32)
            for page in pages
        ]

    def keep(self, boxes: np.ndarray, page: PreparedPage) -> np.ndarray:
        return boxes[boxes[:, 1] > 0.5]

    def regions(self, boxes: np.ndarray, page_number: int) -> list[dict]:
        return [
            {
                "page": page_number,
                "x": x1,
                "y": y1,
                "width": x2 - x1,
                "height": y2 - y1,
                "type": self.config.labels[int(class_id)],
                "score": score,
            }
            for class_id, score, x1, y1, x2, y2 in boxes.tolist()
        ]

    @property
    def pages(self) -> int:
        return sum(len(batch) for batch in self.batches)


@pytest.fixture
def settings(tmp_path) -> Settings:
    work = tmp_path / "work"
    work.mkdir()
    return Settings(tmp_dir=str(work), render_chunk_pages=4)
