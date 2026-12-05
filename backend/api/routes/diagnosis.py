from fastapi import APIRouter, File, UploadFile, HTTPException, Form
from typing import Optional
import logging
import tempfile
import os

from config import RESPIRATORY_CONDITIONS

router = APIRouter(prefix="/api", tags=["diagnosis"])
logger = logging.getLogger(__name__)


@router.post("/diagnose")
async def diagnose(
    audio_file: Optional[UploadFile] = File(None),
    video_file: Optional[UploadFile] = File(None),
    sensor_data: Optional[str] = Form(None),
    audio_type: str = Form("lung"),
    age: Optional[float] = Form(None),
    gender: Optional[str] = Form(None),
    respiratory_condition: Optional[bool] = Form(None),
    fever_muscle_pain: Optional[bool] = Form(None),
):
    """
    Main diagnosis endpoint - multimodal diagnostics

    audio_type: "lung" for stethoscope/breath recordings (feeds the diagnosis),
                "cough" for cough recordings (returns dry/wet cough type as a finding).
    age, gender, respiratory_condition, fever_muscle_pain: optional questionnaire
                answers, used by the cough model when it was trained with them.
    """
    try:
        from ml_models.model_manager import model_manager
        
        if not audio_file and not video_file and not sensor_data:
            raise HTTPException(status_code=400, detail="At least one input required")
        if audio_type not in ("lung", "cough"):
            raise HTTPException(status_code=400, detail="audio_type must be 'lung' or 'cough'")
        
        audio_pred = None
        cough_pred = None
        video_pred = None
        sensor_pred = None
        
        if audio_file and audio_type == "cough":
            info = {"age": age, "gender": gender, "respiratory_condition": respiratory_condition,
                    "fever_muscle_pain": fever_muscle_pain}
            cough_pred = await _process_audio(audio_file, model_manager.cough_model, info)
        elif audio_file:
            audio_pred = await _process_audio(audio_file, model_manager.audio_model)
        if video_file:
            video_pred = await _process_video(video_file)
        if sensor_data:
            sensor_pred = await _process_sensor(sensor_data)
        
        final = {}
        if audio_pred or video_pred or sensor_pred:
            final = model_manager.ensemble_predict(
                audio=audio_pred,
                video=video_pred,
                sensor=sensor_pred,
            )
        
        findings = {}
        if cough_pred:
            findings["cough_type"] = {
                "type": cough_pred["condition"],
                "confidence": float(cough_pred["confidence"]),
                "wet_probability": cough_pred.get("wet_probability"),
                "coughs_detected": cough_pred.get("coughs_detected"),
                "mock": cough_pred.get("mock", False),
            }
        if audio_pred and audio_pred.get("findings"):
            findings.update(audio_pred["findings"])  # crackles / wheezes

        if audio_pred is None and video_pred is None and sensor_pred is None:
            # cough-only request: no condition prediction from a cough clip
            return {"success": True, "prediction": None, "confidence": None,
                    "findings": findings, "scores": {}}

        return {
            "success": True,
            "prediction": final["condition"],
            "confidence": float(final["confidence"]),
            "class_scores": dict(zip(
                [RESPIRATORY_CONDITIONS[i] for i in range(len(RESPIRATORY_CONDITIONS))],
                final.get("scores", []))),
            "modalities_used": final.get("modalities_used", []),
            "modalities_skipped": final.get("modalities_skipped", []),
            "mock": final.get("mock", False),
            "findings": findings,
            "scores": {
                "audio": audio_pred["confidence"] if audio_pred else None,
                "video": video_pred["confidence"] if video_pred else None,
                "sensor": sensor_pred["confidence"] if sensor_pred else None
            }
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Diagnosis error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


async def _process_audio(audio_file: UploadFile, model, info=None):
    """Process audio with the given (already loaded) audio or cough model"""
    try:
        suffix = os.path.splitext(audio_file.filename or "")[1] or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            contents = await audio_file.read()
            tmp.write(contents)
            tmp_path = tmp.name
        
        try:
            return model.predict(tmp_path, info)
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
            return model.predict(tmp_path, info)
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
