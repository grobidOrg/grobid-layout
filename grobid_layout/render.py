"""Rendering of the pages of a PDF with poppler, as JPEG images.

The layout models were evaluated on pages rendered by poppler and saved as JPEG (pdf2image,
then Pillow at its default quality), and pdftoppm's own JPEG output has exactly the same
pixels: another renderer, or no JPEG compression, changes some of the boxes. The fonts poppler
finds matter in the same way for the PDFs that do not embed theirs (see the Docker image).

A document is rendered a range of pages at a time, so that its first pages reach the model
while the next ones are rendered, and its images never sit on disk or in memory all at once.
"""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

_PAGE_FILE = re.compile(r"page-(\d+)\.jpg")
_PAGES = re.compile(r"^Pages:\s+(\d+)\s*$", re.MULTILINE)


class RenderError(Exception):
    """The PDF cannot be rendered: not a PDF, damaged, or protected by a password."""


class RenderTimeout(RenderError):
    """poppler did not finish in the time given."""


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


async def _run(command: list[str], timeout: float, what: str) -> str:
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
    except OSError as e:
        raise PopplerMissing(f"Cannot run {command[0]} (poppler): {e}") from e
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout)
    except TimeoutError:
        _kill(process)
        await process.wait()
        raise RenderTimeout(f"{command[0]} did not {what} within {timeout:g} s") from None
    except asyncio.CancelledError:
        # the request was dropped: do not leave poppler running for nobody
        _kill(process)
        raise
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
    pdf: Path, first: int, last: int, dpi: int, directory: Path, timeout: float, pdftoppm: str = "pdftoppm"
) -> list[Path]:
    """Render the pages first to last (from 1, both included) as JPEG files in the directory,
    which must be empty, and return them in page order."""
    command = [pdftoppm, "-r", str(dpi), "-jpeg", "-f", str(first), "-l", str(last), str(pdf)]
    await _run([*command, str(directory / "page")], timeout, f"render the pages {first} to {last}")
    files = page_files(directory)
    if len(files) != last - first + 1:
        raise RenderError(f"pdftoppm rendered {len(files)} of the pages {first} to {last}")
    return files


def page_files(directory: Path) -> list[Path]:
    """The page images of a directory, ordered by page number (pdftoppm pads the numbers to
    the page count of the document)."""
    numbered = []
    for path in directory.iterdir():
        match = _PAGE_FILE.fullmatch(path.name)
        if match:
            numbered.append((int(match.group(1)), path))
    return [path for _, path in sorted(numbered)]


def read_page(path: Path) -> np.ndarray:
    """A page image as OpenCV reads it: 8-bit, 3 channels, blue first."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RenderError(f"Unreadable page image {path.name}")
    return image


def chunks(pages: int, size: int) -> list[tuple[int, int]]:
    """The page ranges (first, last), from 1 and both included, to render a document by."""
    return [(start, min(pages, start + size - 1)) for start in range(1, pages + 1, size)]
