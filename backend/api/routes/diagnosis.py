from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from typing import Optional
import logging
import tempfile
import os

router = APIRouter(prefix="/api", tags=["diagnosis"])
logger = logging.getLogger(__name__)


@router.post("/diagnose")
async def diagnose(
    audio_file: Optional[UploadFile] = File(None),
    video_file: Optional[UploadFile] = File(None),
    sensor_data: Optional[str] = Form(None)
):
    """Main diagnosis endpoint - multimodal diagnostics"""
    try:
        from ml_models.model_manager import ModelManager
        
        if not audio_file and not video_file and not sensor_data:
            raise HTTPException(status_code=400, detail="At least one input required")
        
        model_manager = ModelManager()
        
        audio_pred = None
        video_pred = None
        sensor_pred = None
        
        if audio_file:
            audio_pred = await _process_audio(audio_file)
        if video_file:
            video_pred = await _process_video(video_file)
        if sensor_data:
            sensor_pred = await _process_sensor(sensor_data)
        
        final = model_manager.ensemble_predict(
            audio=audio_pred,
            video=video_pred,
            sensor=sensor_pred
        )
        
        return {
            "success": True,
            "prediction": final["condition"],
            "confidence": float(final["confidence"]),
            "scores": {
                "audio": audio_pred["confidence"] if audio_pred else None,
                "video": video_pred["confidence"] if video_pred else None,
                "sensor": sensor_pred["confidence"] if sensor_pred else None
            }
        }
    
    except Exception as e:
        logger.error(f"Diagnosis error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


async def _process_audio(audio_file: UploadFile):
    """Process audio"""
    try:
        from ml_models.audio_model import AudioModel
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            contents = await audio_file.read()
            tmp.write(contents)
            tmp_path = tmp.name
        
        try:
            model = AudioModel()
            return model.predict(tmp_path)
        finally:
            os.unlink(tmp_path)
    except Exception as e:
        logger.error(f"Audio error: {str(e)}")
        return None


async def _process_video(video_file: UploadFile):
    """Process video"""
    try:
        from ml_models.video_model import VideoModel
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            contents = await video_file.read()
            tmp.write(contents)
            tmp_path = tmp.name
        
        try:
            model = VideoModel()
            return model.predict(tmp_path)
        finally:
            os.unlink(tmp_path)
    except Exception as e:
        logger.error(f"Video error: {str(e)}")
        return None


async def _process_sensor(sensor_data: str):
    """Process sensor"""
    try:
        from ml_models.sensor_model import SensorModel
        import json
        
        data = json.loads(sensor_data)
        model = SensorModel()
        return model.predict(data)
    except Exception as e:
        logger.error(f"Sensor error: {str(e)}")
        return None
