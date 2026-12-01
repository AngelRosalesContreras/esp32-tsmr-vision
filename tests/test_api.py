import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_png_bytes
from tsmr.api import create_app
from tsmr.config import Settings


@pytest.fixture()
def client(pipeline):
    with TestClient(create_app(pipeline=pipeline, settings=Settings(max_upload_mb=1, max_batch_files=4))) as c:
        yield c


def post_image(client, data, name="a.png", ctype="image/png"):
    return client.post("/predict", files={"file": (name, data, ctype)})


def test_health_info_stats(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True
    info = client.get("/info").json()
    assert info["classes"] == ["Derecha", "Izquierda"] and info["limits"]["max_upload_mb"] == 1
    assert client.get("/stats").json()["requests_total"] == 0


def test_predict_ok(client, png_bytes):
    r = post_image(client, png_bytes)
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "a.png" and body["decision"] in ("Derecha", "Izquierda")
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["image_size"] == [96, 64] and body["timings_ms"]["total"] > 0
    stats = client.get("/stats").json()
    assert stats["requests_total"] == 1 and stats["images_total"] == 1 and "p95" in stats["latency_ms"]


def test_predict_accepts_jpeg_and_ignores_declared_content_type(client):
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (50, 50), (9, 9, 9)).save(buf, format="JPEG")
    assert post_image(client, buf.getvalue(), "x.bin", "application/octet-stream").status_code == 200


def test_predict_invalid_inputs(client):
    assert post_image(client, b"no soy una imagen").status_code == 400
    assert post_image(client, b"").status_code == 400
    assert client.post("/predict").status_code == 422  # falta el campo file
    assert client.get("/stats").json()["errors_total"] == 2


def test_predict_too_large(client):
    big = make_png_bytes(size=(1500, 1500))  # PNG de ruido plano pesa poco; forzamos bytes extra
    big += b"\0" * (2 * 1024 * 1024)
    assert post_image(client, big).status_code == 413


def test_batch_mixed(client, png_bytes):
    files = [("files", ("ok1.png", png_bytes, "image/png")),
             ("files", ("roto.png", b"xxx", "image/png")),
             ("files", ("ok2.png", make_png_bytes((0, 0, 255)), "image/png"))]
    r = client.post("/predict/batch", files=files)
    assert r.status_code == 200
    body = r.json()
    assert (body["count"], body["ok"], body["errors"]) == (3, 2, 1)
    assert [x["filename"] for x in body["results"]] == ["ok1.png", "roto.png", "ok2.png"]
    assert [x["ok"] for x in body["results"]] == [True, False, True]
    assert body["results"][1]["error"] and body["results"][0]["prediction"]["decision"]


def test_batch_limits(client, png_bytes):
    files = [("files", (f"{i}.png", png_bytes, "image/png")) for i in range(5)]
    assert client.post("/predict/batch", files=files).status_code == 413
    assert client.post("/predict/batch").status_code == 422


def test_batch_matches_single(client, png_bytes):
    single = post_image(client, png_bytes).json()
    batch = client.post("/predict/batch", files=[("files", ("a.png", png_bytes, "image/png"))]).json()
    for k, v in single["probabilities"].items():
        assert batch["results"][0]["prediction"]["probabilities"][k] == pytest.approx(v, abs=1e-4)


def test_web_ui_and_docs(client):
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "/predict" in r.text
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").json()["paths"].keys() >= {"/predict", "/predict/batch", "/health"}
    assert client.get("/favicon.ico").status_code == 204


def test_service_without_model_reports_503(tmp_path):
    app = create_app(settings=Settings(model_path=tmp_path / "no_hay.pt"))
    with TestClient(app) as c:
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["model_loaded"] is False and "no_hay.pt" in h.json()["detail"]
        assert c.post("/predict", files={"file": ("a.png", make_png_bytes(), "image/png")}).status_code == 503
        assert c.get("/info").status_code == 503
        assert c.get("/").status_code == 200  # la interfaz sigue disponible


def test_service_loads_model_from_settings(random_weights):
    with TestClient(create_app(settings=Settings(model_path=random_weights))) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/info").json()["model_load_ms"] > 0
