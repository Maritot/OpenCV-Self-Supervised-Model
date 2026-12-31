"""
FastAPI Backend & Interactive Web Frontend Server
for Self-Supervised Visual Traversability and Scene Understanding.
"""

import base64
import io
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.data.class_mapping import (
    CLASS_TO_TRAVERSABILITY,
    IGNORE_INDEX,
    RELLIS3D_CLASSES,
    RELLIS3D_COLOR_MAP,
    TRAVERSABILITY_CLASSES,
    TRAVERSABILITY_COLOR_MAP,
    colorize_semantic_mask,
    colorize_traversability_mask,
    semantic_to_traversability,
)
from src.data.transforms import SegmentationTransform
from src.models.baseline_deeplabv3 import SupervisedDeepLabV3
from src.models.decoders import DINOv2Segmentor
from src.models.traversability_head import compute_predictive_entropy
from src.visualization.overlay import create_alpha_overlay, create_uncertainty_heatmap

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
RUNS_DIR = BASE_DIR / "runs"
DATA_DIR = BASE_DIR / "data" / "rellis3d"

app = FastAPI(
    title="Off-Road Traversability & Scene Understanding Lab",
    description="Interactive inference UI for testing DINOv2 SSL vs Supervised Segmentation models.",
    version="1.0.0",
)

# Mount static assets
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# In-memory model cache: (model_type, resolved_checkpoint_path) -> (model, checkpoint_label)
_MODEL_CACHE: Dict[Tuple[str, str], Tuple[torch.nn.Module, str]] = {}
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_INPUT_SIZE = (448, 448)
_TRANSFORM = SegmentationTransform(target_size=_INPUT_SIZE, is_training=False)


def _discover_checkpoints() -> List[Dict[str, str]]:
    """Scans runs/ for saved .pth model checkpoints."""
    checkpoints: List[Dict[str, str]] = []
    if not RUNS_DIR.exists():
        return checkpoints

    for pth in sorted(RUNS_DIR.rglob("*.pth")):
        rel = pth.relative_to(BASE_DIR).as_posix()
        name_lower = rel.lower()
        model_type = "supervised" if "supervised" in name_lower else "dinov2"
        checkpoints.append({
            "path": rel,
            "label": f"{pth.parent.name}/{pth.name}",
            "model_type": model_type,
        })
    return checkpoints


def _discover_samples(limit: int = 8) -> List[Dict[str, str]]:
    """Finds sample RGB images in data/rellis3d for quick 1-click testing."""
    samples: List[Dict[str, str]] = []
    if not DATA_DIR.exists():
        return samples

    for img_path in sorted(DATA_DIR.rglob("pylon_camera_node/*.jpg")):
        rel = img_path.relative_to(DATA_DIR).as_posix()
        seq = img_path.parent.parent.name
        samples.append({
            "id": rel,
            "label": f"Seq {seq} — {img_path.name}",
            "url": f"/api/sample?path={rel}",
        })
        if len(samples) >= limit:
            break
    return samples


def _resolve_checkpoint(model_type: str, requested_ckpt: Optional[str]) -> Optional[Path]:
    """Resolves a safe checkpoint path inside BASE_DIR, or falls back to default."""
    if requested_ckpt and requested_ckpt != "none":
        candidate = (BASE_DIR / requested_ckpt).resolve()
        if BASE_DIR in candidate.parents and candidate.is_file() and candidate.suffix == ".pth":
            return candidate

    default_dir = "exp_dinov2_100pct" if model_type == "dinov2" else "exp_supervised_100pct"
    default_ckpt = RUNS_DIR / default_dir / "best_model.pth"
    if default_ckpt.is_file():
        return default_ckpt
    return None


def _get_model(model_type: str, requested_ckpt: Optional[str]) -> Tuple[torch.nn.Module, str]:
    """Loads and caches the requested segmentation model."""
    ckpt_path = _resolve_checkpoint(model_type, requested_ckpt)
    ckpt_key = str(ckpt_path) if ckpt_path else "untrained_init"
    cache_key = (model_type, ckpt_key)

    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    if model_type == "dinov2":
        model: torch.nn.Module = DINOv2Segmentor(
            model_name="dinov2_vits14",
            num_classes=len(RELLIS3D_CLASSES),
            decoder_type="mlp",
            freeze_backbone=True,
        )
    elif model_type == "supervised":
        model = SupervisedDeepLabV3(
            num_classes=len(RELLIS3D_CLASSES),
            pretrained=(ckpt_path is None),
        )
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported model_type: {model_type}")

    ckpt_label = "Pretrained backbone (no fine-tuned checkpoint)"
    if ckpt_path is not None:
        checkpoint = torch.load(ckpt_path, map_location=_DEVICE, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        model.load_state_dict(state_dict)
        ckpt_label = ckpt_path.relative_to(BASE_DIR).as_posix()

    model.to(_DEVICE)
    model.eval()
    _MODEL_CACHE[cache_key] = (model, ckpt_label)
    return model, ckpt_label


def _encode_rgb_to_data_url(rgb_img: np.ndarray) -> str:
    """Encodes an RGB uint8 numpy array into a base64 PNG data URL."""
    bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode output image as PNG.")
    b64 = base64.b64encode(buffer.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _rgb_tuple_to_hex(rgb: Tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


@app.get("/")
async def index() -> FileResponse:
    """Serves the interactive frontend page."""
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)


@app.get("/api/metadata")
async def get_metadata() -> JSONResponse:
    """Returns device status, available checkpoints, sample images, and class legend."""
    checkpoints = _discover_checkpoints()
    samples = _discover_samples()
    return JSONResponse({
        "device": _DEVICE.upper(),
        "input_size": list(_INPUT_SIZE),
        "checkpoints": checkpoints,
        "samples": samples,
        "traversability_legend": [
            {
                "id": 0,
                "name": "Traversable",
                "description": "Firm terrain (dirt, grass, asphalt, concrete)",
                "color": _rgb_tuple_to_hex(TRAVERSABILITY_COLOR_MAP[0]),
            },
            {
                "id": 1,
                "name": "Non-Traversable",
                "description": "Obstacles & impassable regions (trees, vehicles, barriers, sky)",
                "color": _rgb_tuple_to_hex(TRAVERSABILITY_COLOR_MAP[1]),
            },
            {
                "id": 2,
                "name": "Uncertain / Risk",
                "description": "Hazardous or ambiguous terrain (mud, puddles, water, dense bush)",
                "color": _rgb_tuple_to_hex(TRAVERSABILITY_COLOR_MAP[2]),
            },
        ],
    })


@app.get("/api/sample")
async def get_sample_image(path: str) -> FileResponse:
    """Safely serves a sample test image from data/rellis3d."""
    candidate = (DATA_DIR / path).resolve()
    if DATA_DIR.resolve() not in candidate.parents or not candidate.is_file():
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(candidate)


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    model_type: str = Form("dinov2"),
    checkpoint_path: Optional[str] = Form(None),
    alpha: float = Form(0.55),
    uncertainty_threshold: float = Form(0.65),
) -> JSONResponse:
    """Runs semantic segmentation, traversability estimation, and uncertainty analysis on an uploaded test image."""
    if not file.content_type or not file.content_type.startswith("image/"):
        # Also allow generic octet-stream if PIL can decode it, otherwise validate via PIL below
        pass

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        image_pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported image file: {exc}") from exc

    orig_w, orig_h = image_pil.size
    alpha = float(np.clip(alpha, 0.0, 1.0))
    uncertainty_threshold = float(np.clip(uncertainty_threshold, 0.0, 1.0))

    model, ckpt_label = _get_model(model_type=model_type, requested_ckpt=checkpoint_path)

    # Preprocess for model
    image_tensor, _ = _TRANSFORM(image_pil)
    input_batch = image_tensor.unsqueeze(0).to(_DEVICE)

    start_t = time.perf_counter()
    with torch.no_grad():
        logits = model(input_batch)
        sem_preds = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
        entropy_map = compute_predictive_entropy(logits).squeeze(0).cpu().numpy()
    inference_ms = (time.perf_counter() - start_t) * 1000.0

    # Project semantics -> traversability
    trav_mask = semantic_to_traversability(sem_preds)

    # Escalate high-entropy traversable/non-traversable pixels to Uncertain/Risk when above threshold
    high_risk_mask = entropy_map >= uncertainty_threshold
    trav_risk_adjusted = trav_mask.copy()
    trav_risk_adjusted[high_risk_mask & (trav_mask != IGNORE_INDEX)] = 2

    # Build RGB visual panels at model resolution (448x448)
    resized_rgb = np.array(image_pil.resize((_INPUT_SIZE[1], _INPUT_SIZE[0]), Image.Resampling.BILINEAR))

    sem_color = colorize_semantic_mask(sem_preds)
    sem_overlay = create_alpha_overlay(resized_rgb, sem_color, alpha=alpha)

    trav_color = colorize_traversability_mask(trav_risk_adjusted)
    trav_overlay = create_alpha_overlay(resized_rgb, trav_color, alpha=alpha)

    unc_heatmap = create_uncertainty_heatmap(entropy_map)
    unc_overlay = create_alpha_overlay(resized_rgb, unc_heatmap, alpha=max(0.35, alpha))

    # Compute pixel statistics
    total_pixels = float(sem_preds.size)
    valid_trav = trav_risk_adjusted[trav_risk_adjusted != IGNORE_INDEX]
    valid_count = float(max(1, valid_trav.size))

    trav_pct = float(np.sum(valid_trav == 0) / valid_count * 100.0)
    non_trav_pct = float(np.sum(valid_trav == 1) / valid_count * 100.0)
    uncertain_pct = float(np.sum(valid_trav == 2) / valid_count * 100.0)

    # Top semantic classes
    unique_ids, counts = np.unique(sem_preds, return_counts=True)
    order = np.argsort(-counts)
    top_classes: List[Dict[str, Any]] = []
    for idx in order[:8]:
        cid = int(unique_ids[idx])
        cnt = int(counts[idx])
        pct = float(cnt / total_pixels * 100.0)
        if pct < 0.1:
            continue
        trav_id = CLASS_TO_TRAVERSABILITY.get(cid, IGNORE_INDEX)
        trav_name = TRAVERSABILITY_CLASSES[trav_id] if trav_id in (0, 1, 2) else "Ignored"
        top_classes.append({
            "id": cid,
            "name": RELLIS3D_CLASSES[cid] if cid < len(RELLIS3D_CLASSES) else f"class_{cid}",
            "pct": round(pct, 2),
            "color": _rgb_tuple_to_hex(RELLIS3D_COLOR_MAP.get(cid, (128, 128, 128))),
            "traversability": trav_name,
        })

    return JSONResponse({
        "filename": file.filename or "uploaded_image",
        "original_dimensions": {"width": orig_w, "height": orig_h},
        "processed_dimensions": {"width": _INPUT_SIZE[1], "height": _INPUT_SIZE[0]},
        "model_type": model_type,
        "checkpoint_used": ckpt_label,
        "device": _DEVICE.upper(),
        "inference_ms": round(inference_ms, 1),
        "images": {
            "original": _encode_rgb_to_data_url(resized_rgb),
            "semantic_overlay": _encode_rgb_to_data_url(sem_overlay),
            "traversability_overlay": _encode_rgb_to_data_url(trav_overlay),
            "uncertainty_overlay": _encode_rgb_to_data_url(unc_overlay),
        },
        "stats": {
            "traversable_pct": round(trav_pct, 1),
            "non_traversable_pct": round(non_trav_pct, 1),
            "uncertain_pct": round(uncertain_pct, 1),
            "mean_uncertainty": round(float(np.mean(entropy_map)), 3),
            "high_risk_pct": round(float(np.mean(high_risk_mask) * 100.0), 1),
        },
        "top_classes": top_classes,
    })


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
