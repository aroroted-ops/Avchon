"""
Verification script to test backend structure and imports
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

def verify_backend():
    """Verify all modules can be imported"""
    print("Verifying backend structure...\n")
    
    checks = []
    
    try:
        import config
        print("✓ Config module")
        checks.append(True)
    except Exception as e:
        print(f"✗ Config module: {e}")
        checks.append(False)
    
    try:
        from api.routes import diagnosis
        print("✓ API routes")
        checks.append(True)
    except Exception as e:
        print(f"✗ API routes: {e}")
        checks.append(False)
    
    try:
        from ml_models import model_manager
        print("✓ Model manager")
        checks.append(True)
    except Exception as e:
        print(f"✗ Model manager: {e}")
        checks.append(False)
    
    try:
        from ml_models.audio_model import AudioModel
        print("✓ Audio model")
        checks.append(True)
    except Exception as e:
        print(f"✗ Audio model: {e}")
        checks.append(False)
    
    try:
        from ml_models.video_model import VideoModel
        print("✓ Video model")
        checks.append(True)
    except Exception as e:
        print(f"✗ Video model: {e}")
        checks.append(False)
    
    try:
        from ml_models.sensor_model import SensorModel
        print("✓ Sensor model")
        checks.append(True)
    except Exception as e:
        print(f"✗ Sensor model: {e}")
        checks.append(False)
    
    try:
        from data_pipeline.data_loader import DataLoader
        print("✓ Data loader")
        checks.append(True)
    except Exception as e:
        print(f"✗ Data loader: {e}")
        checks.append(False)
    
    try:
        from data_pipeline.preprocessor import AudioPreprocessor, VideoPreprocessor
        print("✓ Preprocessors")
        checks.append(True)
    except Exception as e:
        print(f"✗ Preprocessors: {e}")
        checks.append(False)
    
    try:
        from data_pipeline.dataset_generator import DatasetGenerator
        print("✓ Dataset generator")
        checks.append(True)
    except Exception as e:
        print(f"✗ Dataset generator: {e}")
        checks.append(False)
    
    try:
        from utils.logger import setup_logging
        print("✓ Logger utility")
        checks.append(True)
    except Exception as e:
        print(f"✗ Logger utility: {e}")
        checks.append(False)
    
    print(f"\n{sum(checks)}/{len(checks)} checks passed")
    
    if all(checks):
        print("\n✓ Backend structure verified successfully!")
        return True
    else:
        print("\n✗ Some checks failed")
        return False


if __name__ == "__main__":
    success = verify_backend()
    sys.exit(0 if success else 1)
