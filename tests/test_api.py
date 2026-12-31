"""
Integration tests for the FastAPI inference backend and static frontend.
"""

import io
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_frontend_routes():
    res = client.get("/")
    assert res.status_code == 200
    assert "Off-Road Visual Traversability Lab" in res.text

    css_res = client.get("/static/styles.css")
    assert css_res.status_code == 200

    js_res = client.get("/static/app.js")
    assert js_res.status_code == 200


def test_metadata_endpoint():
    res = client.get("/api/metadata")
    assert res.status_code == 200
    data = res.json()
    assert "device" in data
    assert data["input_size"] == [448, 448]
    assert len(data["traversability_legend"]) == 3


def test_predict_endpoint_with_test_image():
    # Generate an in-memory RGB PNG test image
    arr = np.zeros((128, 128, 3), dtype=np.uint8)
    arr[:40, :] = [135, 206, 235]  # sky-like top
    arr[40:, :] = [34, 139, 34]    # grass-like bottom
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    buf.seek(0)

    res = client.post(
        "/api/predict",
        files={"file": ("test_terrain.png", buf, "image/png")},
        data={
            "model_type": "dinov2",
            "alpha": "0.55",
            "uncertainty_threshold": "0.65",
        },
    )
    assert res.status_code == 200
    payload = res.json()
    assert payload["filename"] == "test_terrain.png"
    assert payload["processed_dimensions"] == {"width": 448, "height": 448}
    assert set(payload["images"].keys()) == {
        "original",
        "semantic_overlay",
        "traversability_overlay",
        "uncertainty_overlay",
    }
    for url in payload["images"].values():
        assert url.startswith("data:image/png;base64,")

    stats = payload["stats"]
    assert 0.0 <= stats["mean_uncertainty"] <= 1.0
    total_pct = stats["traversable_pct"] + stats["non_traversable_pct"] + stats["uncertain_pct"]
    assert 99.5 <= total_pct <= 100.5


def test_predict_rejects_invalid_file():
    res = client.post(
        "/api/predict",
        files={"file": ("not_an_image.txt", io.BytesIO(b"hello world"), "text/plain")},
        data={"model_type": "dinov2"},
    )
    assert res.status_code == 400
