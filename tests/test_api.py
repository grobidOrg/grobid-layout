"""The HTTP service, with a model that needs no weights."""

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from grobid_layout.api import create_app
from grobid_layout.config import Settings
from grobid_layout.engine import LayoutEngine, Overloaded

from .conftest import PAGE_HEIGHT, FakeModel, make_pdf, needs_poppler

pytestmark = needs_poppler


@pytest.fixture
def client(settings):
    settings.max_upload_mb = 1
    settings.max_batch_files = 3
    settings.max_pages = 20
    app = create_app(engine=LayoutEngine(settings, model=FakeModel()))
    with TestClient(app) as client:
        deadline = time.time() + 30
        while client.get("/ready").status_code != 200:
            assert time.time() < deadline, client.get("/ready").text
            time.sleep(0.02)
        yield client


def upload(path, name=None):
    return {"file": (name or path.name, path.read_bytes(), "application/pdf")}


def test_health_and_ready(client):
    assert client.get("/health").json()["status"] == "ok"
    ready = client.get("/ready").json()
    assert ready["ready"] is True
    assert ready["model"] == "fake-layout"
    assert ready["device"] == "cpu"
    assert ready["tuning"]["inference_workers"] >= 1


def test_health_tells_what_the_service_runs_on(client, tmp_path):
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["ready"] is True
    assert "error" not in health
    assert health["model"]["name"] == "fake-layout"
    assert health["model"]["loaded"] is True
    assert health["model"]["labels"] == 2
    # with those of the cache of this machine, if it has some
    assert "fake-layout" in health["model"]["available"]
    assert health["hardware"]["device"] == "cpu"
    assert health["hardware"]["devices"] == ["cpu"]
    assert health["hardware"]["gpus_in_use"] == 0
    assert health["hardware"]["cpus"] >= health["hardware"]["physical_cores"] >= 1
    assert health["runtime"]["poppler"]
    assert health["sizing"]["inference_workers"] >= 1
    assert health["limits"]["max_pages"] == 20
    assert health["limits"]["max_upload_mb"] == 1
    assert health["activity"] == {
        "documents_in_flight": 0,
        "documents_waiting": 0,
        "pages_queued": 0,
        "documents": 0,
        "documents_failed": 0,
        "pages_skipped": 0,
        "pages": 0,
        "pages_by_device": {"cpu": 0},
    }

    assert client.post("/process", files=upload(make_pdf(tmp_path / "a.pdf", [400, 500]))).status_code == 200
    # 21 pages, one more than the service takes
    assert client.post("/process", files=upload(make_pdf(tmp_path / "b.pdf", [400] * 21))).status_code == 413
    activity = client.get("/health").json()["activity"]
    assert activity["documents"] == 1
    assert activity["documents_failed"] == 1
    assert activity["pages"] == 2
    assert activity["pages_by_device"] == {"cpu": 2}


def test_health_counts_the_gpus_and_lists_the_models(settings, tmp_path, monkeypatch):
    models = tmp_path / "models"
    for name in ("PP-DocLayout-L", "PP-DocLayout-S"):
        (models / name).mkdir(parents=True)
        for file in ("inference.onnx", "inference.yml"):
            (models / name / file).write_bytes(b"")
    (models / "not-a-model").mkdir()
    settings.model_dir = str(models)
    shown = [
        {"index": 0, "name": "Tesla V100", "memory_total_mb": 16384, "memory_used_mb": 900,
         "utilization_percent": 40, "temperature_celsius": 50},
        {"index": 1, "name": "Tesla V100", "memory_total_mb": 16384, "memory_used_mb": 880,
         "utilization_percent": 35, "temperature_celsius": None},
    ]  # fmt: skip
    monkeypatch.setattr("grobid_layout.hardware.nvidia_gpus", lambda: shown)
    app = create_app(engine=LayoutEngine(settings, model=FakeModel(device="cuda", gpus=2)))
    with TestClient(app) as client:
        while client.get("/health").json()["status"] != "ok":
            time.sleep(0.02)
        health = client.get("/health").json()
        assert health["hardware"]["devices"] == ["cuda:0", "cuda:1"]
        assert health["hardware"]["gpus_in_use"] == 2
        assert health["hardware"]["gpus_visible"] >= 2
        assert health["hardware"]["gpus"] == shown
        assert health["model"]["available"] == ["PP-DocLayout-L", "PP-DocLayout-S", "fake-layout"]
        pdf = make_pdf(tmp_path / "paper.pdf", [400 + i for i in range(40)])
        assert client.post("/process", files=upload(pdf)).status_code == 200
        pages = client.get("/health").json()["activity"]["pages_by_device"]
        assert set(pages) == {"cuda:0", "cuda:1"} and sum(pages.values()) == 40


def test_process_answers_with_typed_areas_under_elements(client, tmp_path):
    """What grobid-client-python relies on: the PDF as the `file` part, a 200, and a JSON
    object with the array GROBID takes under "elements"."""
    pdf = make_pdf(tmp_path / "paper.pdf", [400, 500])
    response = client.post("/process", files=upload(pdf))
    assert response.status_code == 200
    answer = response.json()
    assert answer["filename"] == "paper.pdf"
    assert answer["num_pages"] == 2
    assert answer["num_elements"] == 2
    assert answer["elements"] == [
        {"page": 1, "x": 0, "y": 0, "width": 400, "height": PAGE_HEIGHT, "type": "figure"},
        {"page": 2, "x": 0, "y": 0, "width": 500, "height": PAGE_HEIGHT, "type": "figure"},
    ]
    assert answer["processing_time_seconds"] >= 0
    assert answer["model"] == "fake-layout"


def test_raw_regions_filters_and_scores(client, tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf", [400])
    raw = client.post("/process?merge_captions=false&scores=true", files=upload(pdf)).json()
    assert raw["elements"] == [
        {"page": 1, "x": 0, "y": 0, "width": 400, "height": PAGE_HEIGHT, "type": "image", "score": 0.9}
    ]
    display = client.post("/process?merge_captions=false&filter=display", files=upload(pdf)).json()
    assert [e["type"] for e in display["elements"]] == ["figure"]
    paratext = client.post("/process?merge_captions=false&filter=paratext", files=upload(pdf)).json()
    assert paratext["elements"] == []
    assert client.post("/process?filter=unknown", files=upload(pdf)).status_code == 422


def test_raw_adds_all_the_model_answered(client, tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf", [400])
    plain = client.post("/process", files=upload(pdf)).json()
    answer = client.post("/process?raw=true", files=upload(pdf)).json()
    assert "regions" not in plain
    # what GROBID is sent does not change
    assert answer["elements"] == plain["elements"]
    assert answer["num_elements"] == len(answer["elements"])
    regions = [
        {"page": 1, "x": 0, "y": 0, "width": 400, "height": PAGE_HEIGHT, "type": "image", "score": 0.9},
        # under the threshold: in no other answer
        {"page": 1, "x": 10, "y": 20, "width": 30, "height": 40, "type": "text", "score": 0.1},
    ]
    assert answer["regions"] == regions
    batch = client.post("/batch?raw=true", files=[("files", upload(pdf)["file"])]).json()
    assert batch["results"][0]["regions"] == regions


def test_not_a_pdf(client):
    response = client.post("/process", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400
    assert "not a PDF" in response.json()["detail"]


def test_the_name_of_the_file_does_not_matter(client, tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf", [400])
    assert client.post("/process", files=upload(pdf, "upload.bin")).status_code == 200


def test_missing_file(client):
    assert client.post("/process").status_code == 422


def test_unreadable_pdf(client):
    response = client.post(
        "/process", files={"file": ("broken.pdf", b"%PDF-1.4\nnothing", "application/pdf")}
    )
    assert response.status_code == 422
    assert "broken.pdf" in response.json()["detail"]


def test_too_many_pages(client, tmp_path):
    pdf = make_pdf(tmp_path / "long.pdf", [200] * 21)
    assert client.post("/process", files=upload(pdf)).status_code == 413


def test_no_limit_of_size_by_default(tmp_path):
    settings = Settings(tmp_dir=str(tmp_path))
    settings.validate()
    assert (settings.max_upload_mb, settings.max_pages) == (0, 0)
    app = create_app(engine=LayoutEngine(settings, model=FakeModel()))
    pdf = make_pdf(tmp_path / "long.pdf", [200] * 2100)
    with TestClient(app) as client:
        answer = client.post("/process", files=upload(pdf)).json()
    assert answer["num_pages"] == 2100
    assert answer["skipped_pages"] == []


def test_too_large_an_upload(client):
    body = b"%PDF-1.4\n" + b"0" * (2 << 20)
    response = client.post("/process", files={"file": ("big.pdf", body, "application/pdf")})
    assert response.status_code == 413
    assert "1 MiB" in response.json()["detail"]


def test_overload_is_a_503_with_retry_after(client, tmp_path, monkeypatch):
    async def overloaded(pdf):
        raise Overloaded("too many documents are waiting", retry_after=7)

    monkeypatch.setattr(client.app.state.engine, "process", overloaded)
    response = client.post("/process", files=upload(make_pdf(tmp_path / "paper.pdf", [400])))
    assert response.status_code == 503
    assert response.headers["retry-after"] == "7"


def test_batch(client, tmp_path):
    files = [
        ("files", ("a.pdf", make_pdf(tmp_path / "a.pdf", [400]).read_bytes(), "application/pdf")),
        ("files", ("b.pdf", b"%PDF-1.4\nnothing", "application/pdf")),
        ("files", ("c.pdf", make_pdf(tmp_path / "c.pdf", [500, 600]).read_bytes(), "application/pdf")),
    ]
    answer = client.post("/batch", files=files).json()
    assert [r["filename"] for r in answer["results"]] == ["a.pdf", "c.pdf"]
    assert [r["num_pages"] for r in answer["results"]] == [1, 2]
    assert [(e["filename"], e["status"]) for e in answer["errors"]] == [("b.pdf", 422)]
    assert answer["summary"]["total_files"] == 3
    assert answer["summary"]["successful"] == 2
    assert answer["summary"]["failed"] == 1


def test_batch_of_too_many_files(client, tmp_path):
    pdf = make_pdf(tmp_path / "a.pdf", [400]).read_bytes()
    files = [("files", (f"{i}.pdf", pdf, "application/pdf")) for i in range(4)]
    assert client.post("/batch", files=files).status_code == 413


def test_metrics(client, tmp_path):
    client.post("/process", files=upload(make_pdf(tmp_path / "paper.pdf", [400])))
    text = client.get("/metrics").text
    assert "grobid_layout_pages_total" in text
    assert 'grobid_layout_documents_total{outcome="ok"}' in text


def test_a_document_sent_while_the_model_loads_waits_for_it(settings, tmp_path):
    class SlowStart(LayoutEngine):
        async def start(self):
            await asyncio.sleep(0.5)
            await super().start()

    pdf = make_pdf(tmp_path / "paper.pdf", [400, 500])
    app = create_app(engine=SlowStart(settings, model=FakeModel()))
    with TestClient(app) as client:
        # not ready, as a load balancer or a health check must be told
        assert client.get("/ready").status_code == 503
        assert client.get("/health").json()["status"] == "loading"
        response = client.post("/process", files=upload(pdf))
        assert response.status_code == 200, response.text
        assert response.json()["num_pages"] == 2
        assert client.get("/ready").status_code == 200


def test_not_ready_before_the_model_is_loaded(settings):
    class NeverStarts(LayoutEngine):
        async def start(self):
            raise RuntimeError("no model here")

    app = create_app(engine=NeverStarts(settings, model=FakeModel()))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        deadline = time.time() + 10
        while "no model here" not in client.get("/ready").text:
            assert time.time() < deadline
            time.sleep(0.02)
        assert client.get("/ready").status_code == 503
        # alive, and telling why it is of no use
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "failed" and health.json()["ready"] is False
        assert "no model here" in health.json()["error"]
        assert health.json()["model"]["loaded"] is False
        response = client.post("/process", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")})
        assert response.status_code == 503


def test_the_page_of_the_service(client):
    home = client.get("/", follow_redirects=False)
    # relative, for a service behind a proxy that gives it a prefix
    assert home.status_code in (302, 307) and home.headers["location"] == "ui/"
    page = client.get("/ui/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert 'src="viewer.js"' in page.text
    # asked again at each visit: no page of the version before after an upgrade
    assert page.headers["cache-control"] == "no-cache"
    script = client.get("/ui/viewer.js")
    assert script.status_code == 200 and "javascript" in script.headers["content-type"]
    assert client.get("/ui/viewer.css").status_code == 200
    assert client.get("/ui/nothing.js").status_code == 404


def test_the_page_has_the_files_it_asks_for(client):
    """Every file the page and its script name is served: the PDF viewer among them, which a
    browser refuses when it does not come as JavaScript."""
    import re

    from grobid_layout.api import WEB_DIR

    page = (WEB_DIR / "index.html").read_text()
    script = (WEB_DIR / "viewer.js").read_text()
    named = set(re.findall(r'(?:href|src)="((?!\.\./)[^"#]+)"', page))
    named |= {"vendor/pdfjs/" + name for name in re.findall(r'VENDOR \+ "([^"]+)"', script)}
    named |= set(re.findall(r'from "\./([^"]+)"', script))
    assert {"viewer.css", "viewer.js", "vendor/pdfjs/pdf.min.mjs", "vendor/pdfjs/pdf.worker.min.mjs"} <= named
    for name in sorted(named):
        if name.endswith("/"):
            assert any((WEB_DIR / name).iterdir()), name
            continue
        response = client.get(f"/ui/{name}")
        assert response.status_code == 200, name
        if name.endswith((".js", ".mjs")):
            assert "javascript" in response.headers["content-type"], name
    # what the script asks of the service
    assert "${SERVICE}process" in script and "${SERVICE}health" in script
