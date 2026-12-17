"""Draws one page of a PDF with PDFium, as a JPEG file like those of pdftoppm:

    python pdfium.py PDF PAGE DPI OUTPUT

The service runs it for the pages that take pdftoppm too long (render.render_pages), as a
program of its own: it can be stopped, and a PDF that crashes PDFium does not take the service
with it. It is run by its path: it imports nothing of the package.
"""

import os
import sys


def main(pdf: str, page_number: str, dpi: str, output: str) -> None:
    # one page is drawn on one core: no thread pool for the numeric libraries
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import cv2
    import pypdfium2

    cv2.setNumThreads(0)
    document = pypdfium2.PdfDocument(pdf)
    document.init_forms()  # the content of form fields, which pdftoppm draws
    index = int(page_number) - 1
    page = document[index]
    if page.get_cropbox() != page.get_mediabox():
        # pdftoppm draws the media box, and the coordinates are relative to it. PDFium draws
        # the crop box, which it reads when it loads the page
        page.set_cropbox(*page.get_mediabox())
        page.close()
        page = document[index]
    image = page.render(scale=int(dpi) / 72, force_bitmap_format=pypdfium2.raw.FPDFBitmap_BGR).to_numpy()
    # the JPEG quality of pdftoppm
    if not cv2.imwrite(output, image, [cv2.IMWRITE_JPEG_QUALITY, 75]):
        raise OSError(f"could not write {output}")


if __name__ == "__main__":
    main(*sys.argv[1:])
