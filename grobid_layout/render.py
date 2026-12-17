"""Rendering of the pages of a PDF with poppler, as JPEG images.

The layout models were evaluated on pages rendered by poppler and saved as JPEG (pdf2image,
then Pillow at its default quality), and pdftoppm's own JPEG output has exactly the same
pixels: another renderer, or no JPEG compression, changes some of the boxes. The fonts poppler
finds matter in the same way for the PDFs that do not embed theirs (see the Docker image).

A page that takes poppler too long, a map or a plot of millions of lines, is drawn by PDFium
instead (pdfium.py), which is several times faster on many of them. Its pixels are not the
same: the model finds nearly the same figures and tables, but small boxes move a little.

A document is rendered a range of pages at a time, so that its first pages reach the model
while the next ones are rendered, and its images never sit on disk or in memory all at once.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_PAGE_FILE = re.compile(r"page-(\d+)\.jpg")
_PAGES = re.compile(r"^Pages:\s+(\d+)\s*$", re.MULTILINE)
# Seconds between two looks at the pages pdftoppm has rendered
_PROGRESS_INTERVAL = 1.0


class RenderError(Exception):
    """The PDF cannot be rendered: not a PDF, damaged, or protected by a password."""


class RenderTimeout(RenderError):
    """poppler did not finish in the time given. progress: how far it had come, in pages."""

    def __init__(self, message: str, progress: int = 0):
        super().__init__(message)
        self.progress = progress


class PopplerMissing(RuntimeError):
    """pdftoppm or pdfinfo cannot be run."""


def check_poppler(pdftoppm: str = "pdftoppm", pdfinfo: str = "pdfinfo") -> str:
    """The version of poppler, or PopplerMissing when its tools are not found."""
    for tool in (pdftoppm, pdfinfo):
        if shutil.which(tool) is None:
            raise PopplerMissing(
                f"{tool} not found: the service renders the pages with poppler "
                "(apt install poppler-utils, brew install poppler, conda install poppler)"
            )
    try:
        out = subprocess.run([pdftoppm, "-v"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        raise PopplerMissing(f"Cannot run {pdftoppm}: {e}") from e
    version = (out.stderr or out.stdout).strip().splitlines()
    return version[0] if version else "poppler"


async def _run(
    command: list[str], timeout: float, what: str, progress: Callable[[], int] | None = None
) -> str:
    """The output of a command that has timeout seconds to end, or, with progress, to make
    the number it returns grow: the time starts again every time it does."""
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except OSError as e:
        raise PopplerMissing(f"Cannot run {command[0]} (poppler): {e}") from e
    finished = asyncio.ensure_future(process.communicate())
    clock = asyncio.get_running_loop().time
    deadline = clock() + timeout
    seen = 0
    try:
        while not finished.done():
            left = deadline - clock()
            if left <= 0:
                _kill(process)
                await finished
                raise RenderTimeout(f"{command[0]} did not {what} within {timeout:g} s", seen)
            await asyncio.wait({finished}, timeout=min(left, _PROGRESS_INTERVAL) if progress else left)
            if progress and (done := progress()) > seen:
                seen, deadline = done, clock() + timeout
    except asyncio.CancelledError:
        # the request was dropped: do not leave poppler running for nobody
        _kill(process)
        finished.cancel()
        raise
    output, _ = finished.result()
    text = output.decode("utf-8", "replace").strip()
    if process.returncode != 0:
        raise RenderError(f"{command[0]} could not {what}: {_tail(text)}")
    return text


def _kill(process) -> None:
    try:
        process.kill()
    except ProcessLookupError:
        pass


def _tail(text: str, limit: int = 300) -> str:
    text = " ".join(text.split())
    if not text:
        return "(no output)"
    return "..." + text[-limit:] if len(text) > limit else text


async def page_count(pdf: Path, timeout: float, pdfinfo: str = "pdfinfo") -> int:
    """Number of pages of the PDF, as poppler sees it."""
    output = await _run([pdfinfo, str(pdf)], timeout, "read the PDF")
    match = _PAGES.search(output)
    if match is None or int(match.group(1)) < 1:
        raise RenderError(f"pdfinfo found no page in the PDF: {_tail(output)}")
    return int(match.group(1))


async def render_pages(
    pdf: Path,
    first: int,
    last: int,
    dpi: int,
    directory: Path,
    timeout: float,
    fallback_after: float = 0,
    skip: Callable[[int], bool] | None = None,
    pdftoppm: str = "pdftoppm",
) -> dict[int, Path]:
    """Render the pages first to last (from 1, both included) as JPEG files in the directory,
    which must be empty, and return them by page number.

    timeout: seconds for each page. fallback_after: seconds after which a page is given to
    PDFium, which then has timeout seconds; 0 for never. skip: called with the number of a page
    that could not be drawn in time; True leaves it out and goes on with the next one, otherwise
    RenderTimeout is raised.
    """
    patience = min(fallback_after, timeout) if fallback_after else timeout
    skipped = set()
    start = first
    while start <= last:
        command = [pdftoppm, "-r", str(dpi), "-jpeg", "-f", str(start), "-l", str(last), str(pdf)]

        def rendered(start: int = start) -> int:
            # pdftoppm writes the file of a page once it has drawn it
            return sum(number >= start for number in page_files(directory))

        try:
            await _run(
                [*command, str(directory / "page")], patience, f"render the pages {start} to {last}", rendered
            )
            break
        except RenderTimeout as e:
            stuck = start + e.progress
            # its file, should pdftoppm have been stopped while writing it
            for number, path in page_files(directory).items():
                if number >= stuck:
                    path.unlink(missing_ok=True)
            if not (fallback_after and await _render_with_pdfium(pdf, stuck, dpi, directory, timeout)):
                if skip is None or not skip(stuck):
                    raise RenderTimeout(
                        f"the page {stuck} could not be rendered within {timeout:g} s"
                    ) from None
                skipped.add(stuck)
            start = stuck + 1
    files = page_files(directory)
    if len(files) + len(skipped) != last - first + 1:
        raise RenderError(f"pdftoppm rendered {len(files)} of the pages {first} to {last}")
    return files


async def _render_with_pdfium(pdf: Path, page: int, dpi: int, directory: Path, timeout: float) -> bool:
    """Draw a page with PDFium, in the directory of the others. False when it cannot."""
    partial = directory / f"pdfium-{page}.jpg"
    script = Path(__file__).with_name("pdfium.py")
    # -P: no module is taken from the directory of the script
    command = [sys.executable, "-P", str(script), str(pdf), str(page), str(dpi), str(partial)]
    try:
        await _run(command, timeout, f"render the page {page} with PDFium")
        partial.replace(directory / f"page-{page}.jpg")
    except (RenderError, OSError) as e:
        logger.warning("Page %d: too slow for pdftoppm, and PDFium failed: %s", page, e)
        partial.unlink(missing_ok=True)
        return False
    logger.info("Page %d: too slow for pdftoppm, rendered with PDFium", page)
    return True


def page_files(directory: Path) -> dict[int, Path]:
    """The page images of a directory by page number, in order (pdftoppm pads the numbers to
    the page count of the document)."""
    numbered = {}
    for path in directory.iterdir():
        match = _PAGE_FILE.fullmatch(path.name)
        if match:
            numbered[int(match.group(1))] = path
    return dict(sorted(numbered.items()))


def read_page(path: Path) -> np.ndarray:
    """A page image as OpenCV reads it: 8-bit, 3 channels, blue first."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RenderError(f"Unreadable page image {path.name}")
    return image


def chunks(pages: int, size: int) -> list[tuple[int, int]]:
    """The page ranges (first, last), from 1 and both included, to render a document by."""
    return [(start, min(pages, start + size - 1)) for start in range(1, pages + 1, size)]
