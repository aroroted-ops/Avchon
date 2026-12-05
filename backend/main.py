from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import os
import logging
from api.routes import diagnosis

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Medical Diagnostics API",
    description="Respiratory disease diagnostics using audio, video, and sensor data",
    version="1.0.0"
)

# Enable CORS for Next.js frontend (comma-separated list in CORS_ORIGINS)
CORS_ORIGINS = [o.strip() for o in os.getenv(
    "CORS_ORIGINS", "http://localhost:3000,http://localhost:3001").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics at /metrics (optional dependency)
try:
    from prometheus_fastapi_instrumentator import Instrumentator
    Instrumentator().instrument(app).expose(app, include_in_schema=False)
except ImportError:
    logger.info("prometheus-fastapi-instrumentator not installed; /metrics disabled")


@app.on_event("startup")
async def load_models():
    """Load all models before serving, so /health only answers once they are ready."""
    from ml_models.model_manager import model_manager
    logger.info("Model status at startup: %s", model_manager.get_status())

# Include diagnosis routes
app.include_router(diagnosis.router)


class HealthCheck(BaseModel):
    status: str
    version: str


@app.get("/health", response_model=HealthCheck)
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": "1.0.0"
    }


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Medical Diagnostics API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "diagnose": "/diagnose",
            "models_status": "/models/status",
            "docs": "/docs"
        }
    }


@app.get("/models/status")
async def models_status():
    """Check status of loaded models"""
    from ml_models.model_manager import model_manager
    
    try:
        status = model_manager.get_status()
        return {
            "audio_model_loaded": status.get("audio_model_loaded", False),
            "cough_model_loaded": status.get("cough_model_loaded", False),
            "video_model_loaded": status.get("video_model_loaded", False),
            "sensor_model_loaded": status.get("sensor_model_loaded", False),
            "ensemble_ready": status.get("ensemble_ready", False)
        }
    except Exception as e:
        logger.error(f"Error checking model status: {str(e)}")
        raise HTTPException(status_code=500, detail="Error checking model status")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
