from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from typing import Optional, List
import logging
import numpy as np
import tempfile
import os
from pathlib import Path

router = APIRouter(prefix="/api", tags=["diagnosis"])
logger = logging.getLogger(__name__)


class DiagnosisResponse:
    def __init__(self, condition: str, confidence: float, audio_score: float, 
                 video_score: float, sensor_score: float, details: dict):
        self.condition = condition
        self.confidence = confidence
        self.audio_score = audio_score
        self.video_score = video_score
        self.sensor_score = sensor_score
        self.details = details


@router.post("/diagnose")
async def diagnose(
    audio_file: Optional[UploadFile] = File(None),
    video_file: Optional[UploadFile] = File(None),
    sensor_data: Optional[str] = Form(None)
):
    """
    Main diagnosis endpoint
    
    Accepts:
    - audio_file: WAV audio of respiratory sounds
    - video_file: MP4 video of chest/patient
    - sensor_data: JSON string with accelerometer data
    
    Returns:
    - Predicted condition
    - Confidence score
    - Individual model scores
    - Detailed analysis
    """
    try:
        from ml_models.model_manager import model_manager
        
        # Validate at least one input
        if not audio_file and not video_file and not sensor_data:
            raise HTTPException(
                status_code=400,
                detail="At least one input modality is required (audio, video, or sensor data)"
            )
        
        # Process each modality
        audio_prediction = None
        video_prediction = None
        sensor_prediction = None
        
        # Process audio
        if audio_file:
            audio_prediction = await _process_audio(audio_file)
        
        # Process video
        if video_file:
            video_prediction = await _process_video(video_file)
        
        # Process sensor
        if sensor_data:
            sensor_prediction = await _process_sensor(sensor_data)
        
        # Ensemble predictions
        final_prediction = model_manager.ensemble_predict(
            audio=audio_prediction,
            video=video_prediction,
            sensor=sensor_prediction
        )
        
        return {
            "success": True,
            "prediction": final_prediction["condition"],
            "confidence": float(final_prediction["confidence"]),
            "scores": {
                "audio": audio_prediction["confidence"] if audio_prediction else None,
                "video": video_prediction["confidence"] if video_prediction else None,
                "sensor": sensor_prediction["confidence"] if sensor_prediction else None
            },
            "individual_predictions": {
                "audio": audio_prediction,
                "video": video_prediction,
                "sensor": sensor_prediction
            }
        }
    
    except Exception as e:
        logger.error(f"Diagnosis error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


async def _process_audio(audio_file: UploadFile):
    """Process audio file"""
    try:
        from ml_models.audio_model import AudioProcessor
        from config import AUDIO_MODEL_PATH
        
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            contents = await audio_file.read()
            tmp.write(contents)
            tmp_path = tmp.name
        
        try:
            processor = AudioProcessor()
            prediction = processor.predict(tmp_path)
            return prediction
        finally:
            os.unlink(tmp_path)
    
    except Exception as e:
        logger.error(f"Audio processing error: {str(e)}")
        return None


async def _process_video(video_file: UploadFile):
    """Process video file"""
    try:
        from ml_models.video_model import VideoProcessor
        
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            contents = await video_file.read()
            tmp.write(contents)
            tmp_path = tmp.name
        
        try:
            processor = VideoProcessor()
            prediction = processor.predict(tmp_path)
            return prediction
        finally:
            os.unlink(tmp_path)
    
    except Exception as e:
        logger.error(f"Video processing error: {str(e)}")
        return None


async def _process_sensor(sensor_data: str):
    """Process sensor data"""
    try:
        from ml_models.sensor_model import SensorProcessor
        import json
        
        data = json.loads(sensor_data)
        processor = SensorProcessor()
        prediction = processor.predict(data)
        return prediction
    
    except Exception as e:
        logger.error(f"Sensor processing error: {str(e)}")
        return None


@router.post("/diagnose/audio-only")
async def diagnose_audio_only(audio_file: UploadFile = File(...)):
    """Diagnosis using audio only"""
    try:
        prediction = await _process_audio(audio_file)
        if not prediction:
            raise HTTPException(status_code=400, detail="Audio processing failed")
        return {"success": True, "prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/diagnose/video-only")
async def diagnose_video_only(video_file: UploadFile = File(...)):
    """Diagnosis using video only"""
    try:
        prediction = await _process_video(video_file)
        if not prediction:
            raise HTTPException(status_code=400, detail="Video processing failed")
        return {"success": True, "prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/diagnose/sensor-only")
async def diagnose_sensor_only(sensor_data: str = Form(...)):
    """Diagnosis using sensor data only"""
    try:
        prediction = await _process_sensor(sensor_data)
        if not prediction:
            raise HTTPException(status_code=400, detail="Sensor processing failed")
        return {"success": True, "prediction": prediction}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
