# 🏥 AI Medical Diagnostics System - Quick Reference

## 🚀 30-Second Start

### Terminal 1 - Backend
```bash
cd backend
pip install -r requirements.txt
python setup_data.py
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
python main.py
```

### Terminal 2 - Frontend
```bash
npm install
npm run dev
```

### Browser
Open: **http://localhost:3000**

---

## 📊 System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Next.js Frontend (3000)                 │
├─────────────────────────────────────────────────────────┤
│  • AudioRecorder   • VideoRecorder   • SensorRecorder    │
│  • DiagnosticSystem • DiagnosisResult • useHooks         │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP POST
                     ↓
┌─────────────────────────────────────────────────────────┐
│                 FastAPI Backend (8000)                   │
├─────────────────────────────────────────────────────────┤
│  • /api/diagnose   • /api/diagnose/audio-only            │
│  • /api/diagnose/video-only   • /api/diagnose/sensor    │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┼────────────┐
        ↓            ↓            ↓
   ┌─────────┐  ┌─────────┐  ┌─────────┐
   │  Audio  │  │  Video  │  │ Sensor  │
   │ Model   │  │ Model   │  │ Model   │
   │ (CNN)   │  │(3D CNN) │  │(Dense)  │
   └────┬────┘  └────┬────┘  └────┬────┘
        │            │            │
        └────────────┼────────────┘
                     ↓
           ┌──────────────────┐
           │ Ensemble Manager │
           │  (Weighted Vote) │
           │ 40% + 35% + 25%  │
           └────────┬─────────┘
                    ↓
         ┌─────────────────────┐
         │  Final Prediction   │
         │  + Confidence       │
         │  + Severity Level   │
         └──────────┬──────────┘
                    ↓
         ┌─────────────────────┐
         │   JSON Response     │
         └──────────┬──────────┘
                    │
                    ↓ HTTP Response
         ┌─────────────────────┐
         │ DiagnosisResult UI  │
         │  (Frontend Display) │
         └─────────────────────┘
```

---

## 🎯 Supported Conditions (7)

| Condition | Icon | Severity | Notes |
|-----------|------|----------|-------|
| Healthy Lungs | 🫁 | Low | Normal breathing |
| Asthma | ⚠️ | Medium | Chronic airway disease |
| Pneumonia | 🚨 | High | Lung infection |
| Cough (Dry) | 😤 | Low | No mucus |
| Cough (Wet) | 😷 | Medium | With phlegm |
| Hantavirus | 🦠 | Critical | Severe viral infection |
| Bacterial Infection | ⚠️ | High | Bacterial disease |

---

## 📁 Key Files

### Backend (Python)
| File | Purpose | Size |
|------|---------|------|
| `main.py` | FastAPI app | ~2KB |
| `config.py` | Configuration | ~1.5KB |
| `ml_models/audio_model.py` | Audio CNN | ~3.5KB |
| `ml_models/video_model.py` | Video 3D CNN | ~4KB |
| `ml_models/sensor_model.py` | Sensor Dense | ~3.8KB |
| `ml_models/model_manager.py` | Ensemble | ~3.2KB |
| `train_audio_model.py` | Train audio | ~4.9KB |
| `train_video_model.py` | Train video | ~5.6KB |
| `train_sensor_model.py` | Train sensor | ~4.2KB |

### Frontend (React/TypeScript)
| File | Purpose | Size |
|------|---------|------|
| `app/page.tsx` | Main page | ~1.5KB |
| `components/medical/AudioRecorder.tsx` | Audio UI | ~2.9KB |
| `components/medical/VideoRecorder.tsx` | Video UI | ~3.2KB |
| `components/medical/SensorRecorder.tsx` | Sensor UI | ~3.8KB |
| `components/medical/DiagnosisResult.tsx` | Results UI | ~6.1KB |
| `components/medical/DiagnosticSystem.tsx` | Main system | ~6.2KB |
| `hooks/useAudioRecorder.ts` | Audio hook | ~2.9KB |
| `hooks/useVideoRecorder.ts` | Video hook | ~3.2KB |
| `hooks/useSensorRecorder.ts` | Sensor hook | ~3KB |
| `lib/config.ts` | Config | ~1.6KB |
| `lib/api-client.ts` | API client | ~2.5KB |

---

## 💾 API Endpoints

### Diagnosis Endpoints

#### 1. Multimodal Diagnosis
```http
POST /api/diagnose
Content-Type: multipart/form-data

audio_file: File (optional)
video_file: File (optional)
sensor_data: JSON (optional)

Response:
{
  "success": true,
  "prediction": "asthma",
  "confidence": 0.87,
  "scores": {
    "audio": 0.85,
    "video": 0.89,
    "sensor": 0.86
  }
}
```

#### 2. Audio Only
```http
POST /api/diagnose/audio-only
Content-Type: multipart/form-data
audio_file: File
```

#### 3. Video Only
```http
POST /api/diagnose/video-only
Content-Type: multipart/form-data
video_file: File
```

#### 4. Sensor Only
```http
POST /api/diagnose/sensor-only
Content-Type: multipart/form-data
sensor_data: JSON string
```

### Info Endpoints

```http
GET /health
GET /models/status
GET /docs (Swagger UI)
```

---

## 🎛️ Configuration

### Backend (`backend/config.py`)
```python
# Audio
SAMPLE_RATE = 22050
AUDIO_DURATION = 10
N_MELS = 128

# Video
VIDEO_HEIGHT = 224
VIDEO_WIDTH = 224
VIDEO_FRAME_RATE = 30

# Training
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# Ensemble weights
AUDIO_WEIGHT = 0.4      # 40%
VIDEO_WEIGHT = 0.35     # 35%
SENSOR_WEIGHT = 0.25    # 25%
```

### Frontend (`.env.local`)
```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

---

## 🧪 Testing

### Generate Synthetic Data
```bash
cd backend
python setup_data.py
# Creates: audio, video, sensor samples
```

### Train Models
```bash
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
# Generates: .h5 model files
```

### Verify Backend
```bash
python verify_backend.py
# Checks all imports
```

### Test API
```bash
curl http://localhost:8000/health
curl http://localhost:8000/models/status
open http://localhost:8000/docs
```

---

## 📊 Response Example

```json
{
  "success": true,
  "prediction": "pneumonia",
  "confidence": 0.92,
  "scores": {
    "audio": 0.88,
    "video": 0.95,
    "sensor": 0.89
  }
}
```

**Display Format:**
```
🚨 PNEUMONIA
Confidence: 92%

Audio Score:  88% ████████░░
Video Score:  95% █████████░
Sensor Score: 89% ████████░░

Severity: HIGH
⚠️ Medical Attention Recommended
```

---

## 🔌 Dependencies

### Backend (Python)
- `fastapi` - Web framework
- `tensorflow` - Deep learning
- `librosa` - Audio processing
- `opencv-python` - Video processing
- `numpy`, `pandas`, `scipy` - Data science
- `scikit-learn` - ML utilities

### Frontend (Node.js)
- `next` - React framework
- `react` - UI library
- `typescript` - Type safety
- `tailwindcss` - Styling
- `lucide-react` - Icons
- `sonner` - Notifications

---

## 📖 Documentation Files

| File | Content | Read Time |
|------|---------|-----------|
| `PROJECT_SUMMARY.md` | Overview & architecture | 10 min |
| `SETUP_GUIDE.md` | Complete setup & deployment | 15 min |
| `BACKEND.md` | Backend docs & API | 10 min |
| `FRONTEND.md` | Frontend components & hooks | 10 min |
| `PROJECT_COMPLETION.md` | Completion checklist | 5 min |
| `QUICK_REFERENCE.md` | This file | 5 min |

---

## 🐛 Quick Troubleshooting

| Issue | Solution |
|-------|----------|
| Backend won't start | Check Python 3.8+, run `pip install -r requirements.txt` |
| Frontend won't start | Check Node 16+, run `npm install` |
| No models found | Run `python setup_data.py` and train scripts |
| API connection error | Check backend running, verify `.env.local` URL |
| Microphone permission | Check browser permissions, use HTTPS |
| No sensor data | Device may lack accelerometer |

---

## 🎯 Common Tasks

### Add New Condition
1. Edit `backend/config.py` - Add to `RESPIRATORY_CONDITIONS`
2. Add training data in `backend/data/raw/audio/condition_name/`
3. Retrain models with `python train_*.py`
4. Update `lib/config.ts` in frontend

### Deploy to Production
1. Build frontend: `npm run build`
2. Set production `.env` variables
3. Deploy both to cloud (Vercel, AWS, etc.)
4. Use HTTPS and proper CORS
5. Add authentication layer

### Improve Model Accuracy
1. Collect more real training data
2. Tune hyperparameters in `config.py`
3. Try different model architectures
4. Use data augmentation
5. Implement cross-validation

---

## 📱 Browser Compatibility

### Required APIs
- ✅ `getUserMedia` - Audio/video capture
- ✅ `DeviceMotionEvent` - Sensor access
- ✅ `MediaRecorder` - Audio/video encoding
- ✅ `FormData` - File upload

### Tested On
- ✅ Chrome 90+
- ✅ Firefox 88+
- ✅ Safari 14+
- ✅ Edge 90+

---

## 💡 Tips

1. **Recording Quality**
   - Use quiet environment
   - Keep 10-30 second duration
   - Combine all modalities for best accuracy

2. **Development**
   - Use synthetic data first
   - Test each modality separately
   - Check console for errors

3. **Deployment**
   - Use real training data
   - Implement caching
   - Monitor API performance
   - Enable CORS properly

---

## ⚖️ Legal

- ✅ For educational use only
- ❌ Not for clinical diagnosis
- ❌ Not a replacement for medical advice
- ⚠️ Always consult healthcare professionals

---

## 📞 Support

1. Check `SETUP_GUIDE.md` for detailed setup
2. Review `BACKEND.md` for API details
3. Check `FRONTEND.md` for component docs
4. Read inline code comments
5. Check browser console for errors

---

**Version**: 1.0.0 | **Status**: ✅ Complete | **Updated**: June 2026

Built with ❤️ for medical AI education.
