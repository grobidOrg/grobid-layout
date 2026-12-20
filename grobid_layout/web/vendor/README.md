# Code of others

## pdfjs

[PDF.js](https://mozilla.github.io/pdf.js/) 6.5.438, Apache-2.0, from the npm package
`pdfjs-dist` (https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-6.5.438.tgz, integrity
`sha512-vg8Pw1x+AFKy4AMDvhuWl5cOYV8d698UoEANoFFhc79hqXDnZQqnOXoxw3HG907WHOg1JYOvLhP756boddFxpA==`).
The files are copied as they are:

| Here | In the package |
|---|---|
| `pdf.min.mjs`, `pdf.worker.min.mjs` | `legacy/build/`, the build for the browsers of the last years |
| `cmaps/` | `cmaps/`: the character maps of the PDFs in Chinese, Japanese and Korean |
| `standard_fonts/` | `standard_fonts/`: for the PDFs that do not embed the 14 standard fonts |
| `wasm/` | `wasm/`, without the script sandbox: the JPEG 2000 and JBIG2 decoders, colour management |
| `iccs/` | `iccs/` |
| `LICENSE` | `LICENSE` |

Each directory holds the licences of what is in it. To change the version, take the same files
from the new package and check the page of the service on a few documents.
