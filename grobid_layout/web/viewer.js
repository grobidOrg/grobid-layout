// The page of the service: PDF files are dropped, each is sent to /process, and the areas of the
// answer are drawn on the pages, which PDF.js shows from the file the browser already has.

import * as pdfjs from "./vendor/pdfjs/pdf.min.mjs";

const VENDOR = new URL("./vendor/pdfjs/", import.meta.url).href;
const SERVICE = new URL("../", import.meta.url).href;
pdfjs.GlobalWorkerOptions.workerSrc = VENDOR + "pdf.worker.min.mjs";

// Documents sent at the same time: the service queues what it cannot process at once
const UPLOADS = 3;
const MAX_CANVAS_PIXELS = 16e6;
const ZOOM_STEPS = [0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 1, 1.25, 1.5, 2, 3, 4];
const COLORS = { figure: "#2563c9", table: "#1d8a4e", paratext: "#d97a1c" };

const $ = (id) => document.getElementById(id);
const el = {
  drop: $("drop"), input: $("file-input"), dropNote: $("drop-note"), service: $("service"),
  list: $("documents"), summary: $("summary"), clear: $("clear"),
  title: $("title"), pageNumber: $("page-number"), pageCount: $("page-count"),
  status: $("status"), pages: $("pages"), zoomLevel: $("zoom-level"),
  types: $("types"), details: $("details"), hidden: $("hidden-types"),
};
const emptyMessage = el.pages.querySelector(".empty");

const documents = [];
const queue = [];
// the types that have a line on the right, and those that are not shown
const types = new Set(Object.keys(COLORS));
const hidden = new Set();
let selected = null;
let uploading = 0;

// ---- files

function isPdf(file) {
  return file.type === "application/pdf" || /\.pdf$/i.test(file.name);
}

/** The files of a drop, those of the folders in it included. */
async function droppedFiles(transfer) {
  // the entries have to be taken before the handler returns: the items are gone afterwards
  const entries = [...(transfer.items || [])]
    .filter((item) => item.kind === "file")
    .map((item) => (item.webkitGetAsEntry ? item.webkitGetAsEntry() : null));
  if (!entries.length || entries.some((entry) => !entry)) return [...transfer.files];
  const files = [];
  const walk = async (entry) => {
    if (entry.isFile) {
      files.push(await new Promise((resolve, reject) => entry.file(resolve, reject)));
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        // a directory is read a hundred entries at a time
        const batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await walk(child);
      }
    }
  };
  for (const entry of entries) await walk(entry);
  return files;
}

function addFiles(files) {
  const pdfs = files.filter(isPdf);
  pdfs.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  const others = files.length - pdfs.length;
  el.dropNote.textContent = others
    ? `${others} file${others > 1 ? "s" : ""} left out: not PDF`
    : files.length ? "" : "Nothing to read in what was dropped";
  for (const file of pdfs) {
    const doc = { file, name: file.name, url: URL.createObjectURL(file), state: "queued", removed: false };
    doc.item = documentItem(doc);
    documents.push(doc);
    el.list.append(doc.item);
    queue.push(doc);
    refreshDocument(doc);
  }
  pump();
  if (!selected && documents.length) select(documents[0]);
  refreshSummary();
}

function documentItem(doc) {
  const item = document.createElement("li");
  const open = document.createElement("button");
  open.type = "button";
  open.className = "document";
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = doc.name;
  const state = document.createElement("span");
  state.className = "state";
  open.append(name, state);
  open.title = doc.name;
  open.addEventListener("click", () => select(doc));
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "remove";
  remove.textContent = "×";
  remove.title = `Remove ${doc.name}`;
  remove.setAttribute("aria-label", remove.title);
  remove.addEventListener("click", () => removeDocument(doc));
  item.append(open, remove);
  return item;
}

function removeDocument(doc) {
  doc.removed = true;
  doc.controller?.abort();
  documents.splice(documents.indexOf(doc), 1);
  doc.item.remove();
  if (selected === doc) {
    selected = null;
    select(documents[0] || null);
  }
  URL.revokeObjectURL(doc.url);
  refreshSummary();
}

// ---- requests to the service

function pump() {
  while (uploading < UPLOADS && queue.length) {
    const doc = queue.shift();
    if (!doc.removed) process(doc);
  }
}

async function process(doc) {
  doc.state = "running";
  doc.started = performance.now();
  doc.controller = new AbortController();
  uploading++;
  refreshDocument(doc);
  try {
    const body = new FormData();
    body.append("file", doc.file, doc.name);
    const response = await fetch(`${SERVICE}process`, { method: "POST", body, signal: doc.controller.signal });
    const text = await response.text();
    let answer = null;
    try {
      answer = JSON.parse(text);
    } catch { /* not JSON: an error page of something between the browser and the service */ }
    if (!response.ok) {
      const detail = typeof answer?.detail === "string" ? answer.detail : text.slice(0, 300);
      throw new Error(`${detail || response.statusText} (HTTP ${response.status})`);
    }
    if (!answer || !Array.isArray(answer.elements)) throw new Error("The answer has no elements");
    doc.answer = answer;
    // what the viewer asks of an answer: its elements by page, and how many of each type
    doc.byPage = new Map();
    doc.counts = new Map();
    for (const element of answer.elements) {
      if (!doc.byPage.has(element.page)) doc.byPage.set(element.page, []);
      doc.byPage.get(element.page).push(element);
      doc.counts.set(element.type, (doc.counts.get(element.type) || 0) + 1);
      types.add(element.type);
    }
    doc.state = "done";
  } catch (error) {
    doc.state = "error";
    doc.error = error instanceof TypeError ? `The service did not answer (${error.message})` : error.message;
  } finally {
    doc.controller = null;
    uploading--;
    if (!doc.removed) {
      refreshDocument(doc);
      refreshSummary();
      if (doc === selected) {
        refreshTypes();
        refreshStatus();
        refreshDetails();
        for (const page of view.pages) if (page.visible) drawBoxes(page);
        refreshToolbar();
      }
    }
    pump();
  }
}

function retry(doc) {
  doc.state = "queued";
  queue.unshift(doc);
  refreshDocument(doc);
  refreshSummary();
  refreshStatus();
  pump();
}

// ---- the list of documents

function plural(count, one, many) {
  return `${count} ${count === 1 ? one : many}`;
}

function refreshDocument(doc) {
  const state = doc.item.querySelector(".state");
  doc.item.className = doc.state;
  if (doc.state === "queued") {
    state.textContent = "waiting";
  } else if (doc.state === "running") {
    state.textContent = `detecting… ${Math.round((performance.now() - doc.started) / 1000)} s`;
  } else if (doc.state === "error") {
    state.textContent = doc.error;
  } else {
    const answer = doc.answer;
    const parts = [
      plural(answer.num_pages, "page", "pages"),
      plural(answer.elements.length, "area", "areas"),
      `${answer.processing_time_seconds.toFixed(1)} s`,
    ];
    if (answer.skipped_pages?.length) parts.push(`${answer.skipped_pages.length} skipped`);
    state.textContent = parts.join(" · ");
  }
  state.title = state.textContent;
}

function refreshSummary() {
  document.body.classList.toggle("has-documents", documents.length > 0);
  el.clear.hidden = documents.length === 0;
  if (!documents.length) {
    el.summary.textContent = "None yet.";
    return;
  }
  const count = (state) => documents.filter((doc) => doc.state === state).length;
  const parts = [plural(documents.length, "document", "documents"), `${count("done")} done`];
  const busy = count("running") + count("queued");
  if (busy) parts.push(`${busy} to go`);
  if (count("error")) parts.push(`${count("error")} failed`);
  el.summary.textContent = parts.join(" · ");
}

setInterval(() => {
  for (const doc of documents) if (doc.state === "running") refreshDocument(doc);
  if (selected?.state === "running") refreshStatus();
}, 1000);

function select(doc) {
  if (selected) selected.item.removeAttribute("aria-current");
  selected = doc;
  if (doc) {
    doc.item.setAttribute("aria-current", "true");
    doc.item.scrollIntoView({ block: "nearest" });
  }
  showDocument(doc);
}

// ---- the viewer

const view = { doc: null, pdf: null, loading: null, pages: [], observer: null, generation: 0,
  zoom: "page", scale: 1, first: { width: 612, height: 792 }, current: 1 };

function closeDocument() {
  view.observer?.disconnect();
  view.observer = null;
  for (const page of view.pages) page.task?.cancel();
  view.pages = [];
  view.loading?.destroy();
  view.loading = null;
  view.pdf = null;
  el.pages.replaceChildren();
}

async function showDocument(doc) {
  const generation = ++view.generation;
  closeDocument();
  view.doc = doc;
  view.current = 1;
  refreshToolbar();
  refreshStatus();
  refreshTypes();
  refreshDetails();
  if (!doc) {
    el.pages.append(emptyMessage);
    return;
  }
  const loading = pdfjs.getDocument({
    url: doc.url,
    cMapUrl: VENDOR + "cmaps/", cMapPacked: true,
    standardFontDataUrl: VENDOR + "standard_fonts/",
    wasmUrl: VENDOR + "wasm/", iccUrl: VENDOR + "iccs/",
  });
  view.loading = loading;
  let pdf, first;
  try {
    pdf = await loading.promise;
    first = await pdf.getPage(1);
  } catch (error) {
    if (generation === view.generation) {
      const message = document.createElement("p");
      message.className = "empty";
      message.textContent = `This browser could not open ${doc.name}: ${error.message}`;
      el.pages.replaceChildren(message);
    }
    return;
  }
  if (generation !== view.generation) return;
  view.pdf = pdf;
  const viewport = first.getViewport({ scale: 1 });
  view.first = { width: viewport.width, height: viewport.height };

  view.observer = new IntersectionObserver(onIntersection, { root: el.pages, rootMargin: "100% 0px" });
  const fragment = document.createDocumentFragment();
  for (let number = 1; number <= pdf.numPages; number++) {
    const element = document.createElement("div");
    element.className = "page";
    element.dataset.page = number;
    const boxes = document.createElement("div");
    boxes.className = "boxes";
    element.append(boxes);
    // until a page is opened it is given the size of the first one
    const page = { number, element, boxes, proxy: number === 1 ? first : null, size: null,
      canvas: null, task: null, wanted: null, rendered: null, visible: false };
    view.pages.push(page);
    resize(page);
    fragment.append(element);
  }
  el.pages.append(fragment);
  applyZoom();
  el.pages.scrollTop = 0;
  for (const page of view.pages) view.observer.observe(page.element);
  refreshToolbar();
}

function resize(page) {
  const size = page.size || view.first;
  page.element.style.setProperty("--w", size.width);
  page.element.style.setProperty("--h", size.height);
}

function onIntersection(entries) {
  for (const entry of entries) {
    const page = view.pages[entry.target.dataset.page - 1];
    if (!page) continue;
    page.visible = entry.isIntersecting;
    if (page.visible) {
      render(page);
    } else {
      // far from what is looked at: a long document does not keep a canvas for every page
      page.task?.cancel();
      page.task = null;
      page.wanted = null;
      page.rendered = null;
      page.canvas?.remove();
      page.canvas = null;
      page.boxes.replaceChildren();
    }
  }
}

async function render(page) {
  const generation = view.generation;
  const stale = () => generation !== view.generation || !page.visible;
  if (!page.proxy) {
    try {
      page.proxy = await view.pdf.getPage(page.number);
    } catch {
      return;
    }
    if (stale()) return;
  }
  if (!page.size) {
    const viewport = page.proxy.getViewport({ scale: 1 });
    page.size = { width: viewport.width, height: viewport.height };
    resize(page);
  }
  drawBoxes(page);
  let scale = view.scale * (window.devicePixelRatio || 1);
  const pixels = page.size.width * page.size.height * scale * scale;
  if (pixels > MAX_CANVAS_PIXELS) scale *= Math.sqrt(MAX_CANVAS_PIXELS / pixels);
  const key = scale.toFixed(4);
  if (page.rendered === key || page.wanted === key) return;
  page.task?.cancel();
  const viewport = page.proxy.getViewport({ scale });
  // drawn aside and shown when done: the page keeps its picture while it is drawn again
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(viewport.width);
  canvas.height = Math.ceil(viewport.height);
  const task = page.proxy.render({ canvas, viewport });
  page.task = task;
  page.wanted = key;
  try {
    await task.promise;
  } catch (error) {
    if (page.task === task) {
      page.task = null;
      page.wanted = null;
      if (!(error instanceof pdfjs.RenderingCancelledException)) note(page, `not drawn: ${error.message}`);
    }
    return;
  }
  if (page.task !== task) return;
  page.task = null;
  page.wanted = null;
  if (stale()) return;
  page.canvas?.remove();
  page.canvas = canvas;
  page.rendered = key;
  page.element.prepend(canvas);
}

function note(page, text) {
  const element = document.createElement("div");
  element.className = "note";
  element.textContent = text;
  page.boxes.append(element);
}

function color(type) {
  if (COLORS[type]) return COLORS[type];
  let hash = 0;
  for (const character of type) hash = (hash * 31 + character.codePointAt(0)) % 360;
  return `hsl(${hash} 65% 42%)`;
}

/** The areas of a page, over it: the coordinates of the service are in points from the
 * upper-left corner of the page, and so is the size of the page. */
function drawBoxes(page) {
  page.boxes.replaceChildren();
  const doc = view.doc;
  if (doc?.state !== "done" || !page.size) return;
  for (const element of doc.byPage.get(page.number) || []) {
    const box = document.createElement("div");
    box.className = element.y < 14 ? "box top" : "box";
    box.dataset.type = element.type;
    box.style.setProperty("--c", color(element.type));
    Object.assign(box.style, {
      left: `${(element.x / page.size.width) * 100}%`,
      top: `${(element.y / page.size.height) * 100}%`,
      width: `${(element.width / page.size.width) * 100}%`,
      height: `${(element.height / page.size.height) * 100}%`,
    });
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = element.type;
    box.title = `${element.type} · page ${element.page} · x ${element.x}, y ${element.y}, ` +
      `${element.width} × ${element.height} pt`;
    box.append(tag);
    page.boxes.append(box);
  }
  if (doc.answer.skipped_pages?.includes(page.number)) {
    note(page, "Left out by the service: this page took too long to draw");
  }
}

// ---- zoom and pages

function applyZoom() {
  let scale = view.zoom;
  if (typeof scale !== "number") {
    // the first page as wide as there is room and, for "page", in sight as a whole
    scale = (el.pages.clientWidth - 28) / view.first.width;
    if (view.zoom === "page") scale = Math.min(scale, (el.pages.clientHeight - 28) / view.first.height);
    scale = Math.max(0.1, scale);
  }
  $("zoom-page").setAttribute("aria-pressed", view.zoom === "page");
  $("zoom-width").setAttribute("aria-pressed", view.zoom === "width");
  el.zoomLevel.textContent = `${Math.round(scale * 100)}%`;
  if (Math.abs(scale - view.scale) < 1e-4) return;
  // the page that is looked at stays where it is
  const page = view.pages[view.current - 1]?.element;
  const within = page ? (el.pages.scrollTop - page.offsetTop) / page.offsetHeight : 0;
  view.scale = scale;
  el.pages.style.setProperty("--scale", scale);
  if (page) el.pages.scrollTop = page.offsetTop + within * page.offsetHeight;
  for (const one of view.pages) if (one.visible) render(one);
}

function zoomBy(direction) {
  const steps = direction > 0 ? ZOOM_STEPS : [...ZOOM_STEPS].reverse();
  const next = steps.find((step) => (direction > 0 ? step > view.scale + 0.01 : step < view.scale - 0.01));
  if (next) {
    view.zoom = next;
    applyZoom();
  }
}

function pageAt(offset) {
  let low = 0, high = view.pages.length - 1;
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if (view.pages[middle].element.offsetTop <= offset) low = middle;
    else high = middle - 1;
  }
  return low + 1;
}

function goTo(number) {
  const page = view.pages[Math.min(Math.max(1, number), view.pages.length) - 1];
  if (!page) return;
  el.pages.scrollTop = page.element.offsetTop - 12;
  view.current = page.number;
  refreshToolbar();
}

/** The next page, before or after the one in sight, with a box that is shown. */
function pageWithBoxes(direction) {
  const doc = view.doc;
  if (doc?.state !== "done") return null;
  const shown = (number) => (doc.byPage.get(number) || []).some((element) => !hidden.has(element.type));
  for (let number = view.current + direction; number >= 1 && number <= view.pages.length; number += direction) {
    if (shown(number)) return number;
  }
  return null;
}

function refreshToolbar() {
  const count = view.pages.length;
  el.title.textContent = view.doc?.name || "";
  el.title.title = view.doc?.name || "";
  el.pageCount.textContent = `/ ${count}`;
  el.pageNumber.max = Math.max(1, count);
  if (document.activeElement !== el.pageNumber) el.pageNumber.value = count ? view.current : "";
  el.pageNumber.disabled = !count;
  $("previous-page").disabled = !count || view.current <= 1;
  $("next-page").disabled = !count || view.current >= count;
  $("previous-boxes").disabled = pageWithBoxes(-1) === null;
  $("next-boxes").disabled = pageWithBoxes(1) === null;
  for (const id of ["zoom-in", "zoom-out", "zoom-page", "zoom-width"]) $(id).disabled = !count;
}

let scrolling = false;
el.pages.addEventListener("scroll", () => {
  if (scrolling) return;
  scrolling = true;
  requestAnimationFrame(() => {
    scrolling = false;
    if (!view.pages.length) return;
    // the page a third of the way down what is in sight
    const current = pageAt(el.pages.scrollTop + el.pages.clientHeight / 3);
    if (current !== view.current) {
      view.current = current;
      refreshToolbar();
    }
  });
});

new ResizeObserver(() => {
  if (view.pages.length && typeof view.zoom !== "number") applyZoom();
}).observe(el.pages);

$("previous-page").addEventListener("click", () => goTo(view.current - 1));
$("next-page").addEventListener("click", () => goTo(view.current + 1));
$("previous-boxes").addEventListener("click", () => goTo(pageWithBoxes(-1) ?? view.current));
$("next-boxes").addEventListener("click", () => goTo(pageWithBoxes(1) ?? view.current));
$("zoom-in").addEventListener("click", () => zoomBy(1));
$("zoom-out").addEventListener("click", () => zoomBy(-1));
for (const fit of ["page", "width"]) {
  $(`zoom-${fit}`).addEventListener("click", () => {
    view.zoom = fit;
    applyZoom();
  });
}
el.pageNumber.addEventListener("change", () => {
  const number = parseInt(el.pageNumber.value, 10);
  if (Number.isFinite(number)) goTo(number);
  el.pageNumber.blur();
});

// ---- the types that are shown, and the document

function refreshStatus() {
  const doc = view.doc;
  el.status.className = "status";
  el.status.replaceChildren();
  if (!doc || doc.state === "done") {
    el.status.hidden = true;
    return;
  }
  el.status.hidden = false;
  if (doc.state === "queued") {
    el.status.textContent = "Waiting for the service: the boxes come when it has answered.";
  } else if (doc.state === "running") {
    const seconds = Math.round((performance.now() - doc.started) / 1000);
    el.status.textContent = `The service is detecting the layout… ${seconds} s`;
  } else {
    el.status.classList.add("error");
    el.status.textContent = `No boxes: ${doc.error}`;
    const again = document.createElement("button");
    again.type = "button";
    again.textContent = "Try again";
    again.addEventListener("click", () => retry(doc));
    el.status.append(again);
  }
}

function refreshHidden() {
  // in a style sheet: the pages that are drawn later are covered too
  el.hidden.textContent = [...hidden]
    .map((type) => `.box[data-type="${CSS.escape(type)}"] { display: none; }`)
    .join("\n");
}

function refreshTypes() {
  const counts = view.doc?.counts;
  el.types.replaceChildren(...[...types].map((type) => {
    const item = document.createElement("li");
    const count = counts?.get(type) || 0;
    if (!count) item.className = "none";
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = !hidden.has(type);
    box.addEventListener("change", () => {
      if (box.checked) hidden.delete(type);
      else hidden.add(type);
      refreshHidden();
      refreshToolbar();
    });
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.setProperty("--c", color(type));
    const name = document.createElement("span");
    name.className = "type";
    name.textContent = type;
    const number = document.createElement("span");
    number.className = "count";
    number.textContent = counts ? count : "";
    label.append(box, swatch, name, number);
    item.append(label);
    return item;
  }));
  refreshHidden();
}

function refreshDetails() {
  const doc = view.doc;
  const rows = [];
  if (doc?.state === "done") {
    const answer = doc.answer;
    rows.push(["Pages", answer.num_pages]);
    rows.push(["Areas", answer.elements.length]);
    rows.push(["Time", `${answer.processing_time_seconds.toFixed(2)} s`]);
    rows.push(["Model", answer.model]);
    rows.push(["Device", answer.device]);
    if (answer.skipped_pages?.length) rows.push(["Skipped", `pages ${answer.skipped_pages.join(", ")}`]);
  } else if (doc) {
    rows.push(["File", `${(doc.file.size / 1048576).toFixed(1)} MB`]);
  }
  el.details.replaceChildren(...rows.flatMap(([name, value]) => {
    const term = document.createElement("dt");
    term.textContent = name;
    const description = document.createElement("dd");
    description.textContent = value;
    return [term, description];
  }));
}

$("types-all").addEventListener("click", () => {
  hidden.clear();
  refreshTypes();
  refreshToolbar();
});
$("types-none").addEventListener("click", () => {
  for (const type of types) hidden.add(type);
  refreshTypes();
  refreshToolbar();
});
$("tags").addEventListener("change", (event) => el.pages.classList.toggle("no-tags", !event.target.checked));
el.clear.addEventListener("click", () => {
  for (const doc of [...documents]) removeDocument(doc);
});

// ---- dropping

el.drop.addEventListener("click", () => el.input.click());
el.drop.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    el.input.click();
  }
});
// its own click is not one on the frame around it
el.input.addEventListener("click", (event) => event.stopPropagation());
el.input.addEventListener("change", () => {
  addFiles([...el.input.files]);
  el.input.value = "";
});

// anywhere on the page: a file that misses the frame is not opened by the browser instead
let dragDepth = 0;
const hasFiles = (event) => [...(event.dataTransfer?.types || [])].includes("Files");
window.addEventListener("dragenter", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth++;
  el.drop.classList.add("over");
});
window.addEventListener("dragover", (event) => {
  if (hasFiles(event)) event.preventDefault();
});
window.addEventListener("dragleave", (event) => {
  if (!hasFiles(event)) return;
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) el.drop.classList.remove("over");
});
window.addEventListener("drop", async (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth = 0;
  el.drop.classList.remove("over");
  try {
    addFiles(await droppedFiles(event.dataTransfer));
  } catch (error) {
    el.dropNote.textContent = `The files could not be read: ${error.message}`;
  }
});

// ---- the state of the service, from /health

async function refreshService() {
  let text = "service not reachable", state = "failed", again = 5000;
  try {
    const health = await (await fetch(`${SERVICE}health`)).json();
    if (health.status === "ok") {
      const devices = health.hardware?.devices?.join(", ") || health.hardware?.device || "";
      text = `${health.model?.name || "model"}${devices ? " on " + devices : ""}`;
      state = "ok";
      again = 60000;
    } else if (health.status === "loading") {
      text = `${health.model?.name || "model"} is loading…`;
      state = "";
      again = 2000;
    } else {
      text = `the service could not start: ${health.error || "see its log"}`;
      again = 30000;
    }
  } catch { /* told as not reachable */ }
  el.service.textContent = text;
  el.service.title = text;
  el.service.className = `service ${state}`;
  setTimeout(refreshService, again);
}

refreshService();
refreshToolbar();
refreshTypes();
