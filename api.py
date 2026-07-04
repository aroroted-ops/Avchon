"""
FastAPI REST interface for the AI Respiratory Diagnostics System.

Endpoints
---------
GET  /health              Liveness probe — always returns 200 once the process is up
GET  /ready               Readiness probe — 200 only after the ML model is trained
GET  /conditions          List all detectable conditions with metadata
POST /diagnose            Full multi-modal diagnosis (simulation or real sensor values)
GET  /waveform/{cond}     Simulated audio waveform as JSON (for visualisation)
GET  /motion/{cond}       Simulated chest-motion signal as JSON
GET  /accuracy            Per-class precision / recall on a held-out synthetic set

Run locally
-----------
    uvicorn api:app --reload --port 8000
"""

import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

# Make sure our modules are importable regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import tempfile
import json

import numpy as np

from conditions import CONDITIONS, CONDITION_KEYS
from audio_analyzer import AudioAnalyzer
from touch_analyzer import TouchAnalyzer
from video_analyzer import VideoAnalyzer
from fusion_engine import FusionEngine

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
)
log = logging.getLogger("respiratory-api")

# ── App state (populated at startup) ─────────────────────────────────────────
_state: Dict[str, Any] = {
    "ready": False,
    "engine": None,
    "audio": None,
    "touch": None,
    "video": None,
    "startup_time": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Train the ML model once at startup, before accepting traffic."""
    log.info("Starting up — checking model ...")
    t0 = time.perf_counter()
    engine = FusionEngine()
    
    _state["audio"] = AudioAnalyzer()
    _state["touch"] = TouchAnalyzer()
    _state["video"] = VideoAnalyzer()
    
    if not engine.load():
        log.info("Model not found. Training fusion model ...")
        engine.train(verbose=False)
        
    _state["engine"] = engine
    _state["startup_time"] = time.perf_counter() - t0
    _state["ready"] = True
    log.info(f"Model ready in {_state['startup_time']:.2f}s — accepting requests.")
    yield
    log.info("Shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Respiratory Diagnostics API",
    description=(
        "Multi-modal respiratory condition detection using simulated or real "
        "audio, touch, and video sensor data.\n\n"
        "**DISCLAIMER:** Educational/research use only. Not a medical device."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
if os.path.exists(frontend_path):
    app.mount("/app", StaticFiles(directory=frontend_path, html=True), name="frontend")


# ── Pydantic schemas ──────────────────────────────────────────────────────────

class DiagnoseRequest(BaseModel):
    condition_hint: str = Field(
        "normal",
        description="Condition to simulate when no real sensor data is provided.",
        examples=["pneumonia", "asthma", "copd"],
    )
    # Real sensor overrides — all optional
    touch_sensor: Optional[Dict[str, float]] = Field(
        None,
        description=(
            "Raw touch sensor readings. Keys: percussion_left, percussion_right "
            "(1–5), fremitus_left, fremitus_right (0–3), expansion_left, "
            "expansion_right (cm), tracheal_deviation (cm), chest_rigidity (0–3)."
        ),
    )

    model_config = {"json_schema_extra": {"example": {"condition_hint": "pneumonia"}}}


class DifferentialEntry(BaseModel):
    condition: str
    key: str
    confidence: float


class DiagnosisResponse(BaseModel):
    primary_condition: str
    primary_key: str
    primary_confidence: float
    severity: int
    severity_label: str
    description: str
    recommendations: List[str]
    differential: List[DifferentialEntry]
    audio_findings: Dict[str, Any]
    touch_findings: Dict[str, Any]
    video_findings: Dict[str, Any]
    probabilities: Dict[str, float]
    inference_ms: float


# ── Health / readiness ────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"], summary="Liveness probe")
def health():
    return {"status": "ok"}


@app.get("/ready", tags=["ops"], summary="Readiness probe")
def ready():
    if not _state["ready"]:
        raise HTTPException(status_code=503, detail="Model not yet trained.")
    return {
        "ready": True,
        "startup_seconds": round(_state["startup_time"], 2),
    }


# ── Domain endpoints ──────────────────────────────────────────────────────────

@app.get("/conditions", tags=["diagnostics"], summary="List detectable conditions")
def list_conditions():
    return [
        {
            "key": k,
            "name": v["name"],
            "description": v["description"],
            "severity": v["severity"],
        }
        for k, v in CONDITIONS.items()
    ]


@app.post(
    "/diagnose",
    response_model=DiagnosisResponse,
    tags=["diagnostics"],
    summary="Run multi-modal diagnosis",
)
def diagnose(req: DiagnoseRequest):
    if not _state["ready"]:
        raise HTTPException(status_code=503, detail="Model is initialising, try again shortly.")

    cond = req.condition_hint.lower().replace("-", "_").replace(" ", "_")
    if cond not in CONDITION_KEYS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown condition '{cond}'. Valid options: {CONDITION_KEYS}",
        )

    t0 = time.perf_counter()

    # Audio — always simulated (real path: pass WAV file)
    a_feat, a_find = _state["audio"].analyze(condition_hint=cond)

    # Touch — use real sensor values if supplied, else simulate
    t_feat, t_find = _state["touch"].analyze(
        condition_hint=cond,
        sensor_data=req.touch_sensor,
    )

    # Video — always simulated (real path: pass optical-flow array)
    v_feat, v_find = _state["video"].analyze(condition_hint=cond)

    report = _state["engine"].diagnose(a_feat, t_feat, v_feat, a_find, t_find, v_find)
    report["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    return DiagnosisResponse(**report)

@app.post(
    "/diagnose/upload",
    response_model=DiagnosisResponse,
    tags=["diagnostics"],
    summary="Run diagnosis using uploaded real sensor data files"
)
async def diagnose_upload(
    audio_file: UploadFile = File(..., description="WAV file for audio analysis"),
    video_file: Optional[UploadFile] = File(None, description="MP4 file for video analysis"),
    touch_sensor_json: Optional[str] = Form(None, description="JSON string of touch sensor data"),
    condition_hint: str = Form("normal", description="Fallback condition hint for missing data")
):
    if not _state["ready"]:
        raise HTTPException(status_code=503, detail="Model is initialising, try again shortly.")

    t0 = time.perf_counter()
    
    # Parse touch JSON if provided
    touch_sensor = None
    if touch_sensor_json:
        try:
            touch_sensor = json.loads(touch_sensor_json)
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="Invalid JSON for touch_sensor_json")

    # 1. Process Audio
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        content = await audio_file.read()
        temp_audio.write(content)
        temp_audio_path = temp_audio.name

    try:
        a_feat, a_find = _state["audio"].analyze(source=temp_audio_path, condition_hint=condition_hint)
    except Exception as e:
        os.unlink(temp_audio_path)
        raise HTTPException(status_code=400, detail=f"Audio analysis failed: {str(e)}")
    
    os.unlink(temp_audio_path)

    # 2. Process Video
    if video_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
            content = await video_file.read()
            temp_video.write(content)
            temp_video_path = temp_video.name
            
        try:
            v_feat, v_find = _state["video"].analyze(source=temp_video_path, condition_hint=condition_hint)
        except Exception as e:
            os.unlink(temp_video_path)
            raise HTTPException(status_code=400, detail=f"Video analysis failed: {str(e)}")
            
        os.unlink(temp_video_path)
    else:
        v_feat, v_find = _state["video"].analyze(condition_hint=condition_hint)

    # 3. Process Touch
    t_feat, t_find = _state["touch"].analyze(
        condition_hint=condition_hint,
        sensor_data=touch_sensor,
    )

    report = _state["engine"].diagnose(a_feat, t_feat, v_feat, a_find, t_find, v_find)
    report["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    return DiagnosisResponse(**report)


@app.get(
    "/waveform/{condition}",
    tags=["visualisation"],
    summary="Simulated audio waveform",
)
def waveform(
    condition: str,
    duration_s: float = Query(3.0, ge=1.0, le=10.0, description="Waveform duration in seconds"),
):
    """Returns `{ sample_rate, samples[] }` — ready for plotting or audio playback."""
    cond = condition.lower().replace("-", "_")
    if cond not in CONDITION_KEYS:
        raise HTTPException(status_code=400, detail=f"Unknown condition '{cond}'.")
    sr, wave = _state["audio"].generate_waveform(cond)
    n = int(sr * duration_s)
    return {
        "condition": cond,
        "sample_rate": sr,
        "duration_s": duration_s,
        "samples": wave[:n].tolist(),
    }


@app.get(
    "/motion/{condition}",
    tags=["visualisation"],
    summary="Simulated chest-wall motion signal",
)
def motion(condition: str):
    """Returns chest-displacement time-series at 30 fps (15 s window)."""
    cond = condition.lower().replace("-", "_")
    if cond not in CONDITION_KEYS:
        raise HTTPException(status_code=400, detail=f"Unknown condition '{cond}'.")
    m = _state["video"].generate_motion(cond)
    return {
        "condition": cond,
        "fps": 30,
        "samples": m.tolist(),
    }


@app.get("/accuracy", tags=["diagnostics"], summary="Per-class accuracy on held-out synthetic set")
def accuracy_report():
    """Generates 100 samples per class, runs prediction, returns sklearn metrics."""
    if not _state["ready"]:
        raise HTTPException(status_code=503, detail="Model not ready.")

    import audio_analyzer as _a
    import touch_analyzer as _t
    import video_analyzer as _v
    from sklearn.metrics import classification_report

    rng = np.random.default_rng(42)
    X, y_true = [], []
    for cond in CONDITION_KEYS:
        for _ in range(100):
            af = _a.simulate_features(cond, rng)
            tf = _t.simulate_features(cond, rng)
            vf = _v.simulate_features(cond, rng)
            X.append(np.concatenate([af, tf, vf]))
            y_true.append(cond)

    X = np.array(X, dtype=np.float32)
    engine = _state["engine"]
    y_pred = engine.pipeline.predict(X)

    label_map = {c: CONDITIONS[c]["name"] for c in engine.pipeline.classes_}
    report = classification_report(
        [label_map[c] for c in y_true],
        [label_map[c] for c in y_pred],
        output_dict=True,
    )
    return {"n_samples": len(y_true), "report": report}
