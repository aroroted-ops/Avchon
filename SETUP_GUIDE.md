# 🏥 AI Medical Diagnostics System - Complete Setup & Usage Guide

## 📋 System Overview

A full-stack AI medical diagnostics system for respiratory disease detection using:
- **Audio Analysis**: Respiratory sound classification
- **Video Analysis**: Visual breathing patterns
- **Sensor Data**: Accelerometer vibration patterns
- **Ensemble Prediction**: Combined multimodal analysis

Detects: Healthy Lungs, Asthma, Pneumonia, Cough (Dry/Wet), Hantavirus, Bacterial Infections

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- npm or pnpm

### 1. Backend Setup (Python)

```bash
cd backend

# Install dependencies
pip install -r requirements.txt

# Generate synthetic training data (for testing)
python setup_data.py

# Train the models
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py

# Start API server
python main.py
```

Backend runs on `http://localhost:8000`
- API docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

### 2. Frontend Setup (Next.js)

```bash
# From project root
npm install
# or
pnpm install

# Start development server
npm run dev
# or
pnpm dev
```

Frontend runs on `http://localhost:3000`

### 3. Access the Application

Open browser to `http://localhost:3000`

---

## 📁 Project Structure

```
.
├── backend/                          # Python FastAPI backend
│   ├── main.py                       # FastAPI app entry
│   ├── config.py                     # Configuration
│   ├── requirements.txt               # Python dependencies
│   ├── setup_data.py                 # Generate synthetic data
│   ├── train_*.py                    # Model training scripts
│   │
│   ├── api/
│   │   └── routes/
│   │       └── diagnosis.py          # Diagnosis endpoints
│   │
│   ├── ml_models/
│   │   ├── model_manager.py          # Ensemble predictor
│   │   ├── audio_model.py            # Audio classifier
│   │   ├── video_model.py            # Video analyzer
│   │   ├── sensor_model.py           # Sensor classifier
│   │   └── weights/                  # Trained model files
│   │
│   ├── data_pipeline/
│   │   ├── data_loader.py            # Load training data
│   │   ├── preprocessor.py           # Audio/video/sensor preprocessing
│   │   └── dataset_generator.py      # Synthetic data generation
│   │
│   ├── data/
│   │   ├── raw/                      # Raw training data
│   │   ├── processed/                # Processed data
│   │   └── manifest.json             # Dataset metadata
│   │
│   └── utils/
│       └── logger.py                 # Logging utility
│
├── app/                              # Next.js app directory
│   ├── page.tsx                      # Main diagnostic page
│   ├── layout.tsx                    # Root layout
│   └── globals.css                   # Global styles
│
├── components/
│   ├── medical/                      # Medical components
│   │   ├── AudioRecorder.tsx         # Audio capture UI
│   │   ├── VideoRecorder.tsx         # Video capture UI
│   │   ├── SensorRecorder.tsx        # Sensor data UI
│   │   ├── DiagnosisResult.tsx       # Results display
│   │   ├── DiagnosticSystem.tsx      # Main workflow
│   │   └── index.ts                  # Exports
│   │
│   └── ui/                           # Reusable UI components
│       ├── button.tsx
│       ├── card.tsx
│       ├── tabs.tsx
│       └── ...
│
├── hooks/                            # React hooks
│   ├── useAudioRecorder.ts           # Audio recording hook
│   ├── useVideoRecorder.ts           # Video recording hook
│   └── useSensorRecorder.ts          # Sensor data hook
│
├── lib/                              # Utility functions
│   ├── config.ts                     # Frontend config
│   └── api-client.ts                 # API client
│
├── package.json                      # Frontend dependencies
├── .env.local                        # Environment config
├── tsconfig.json                     # TypeScript config
├── tailwind.config.ts                # Tailwind CSS config
│
├── BACKEND.md                        # Backend documentation
├── FRONTEND.md                       # Frontend documentation
└── README.md                         # This file
```

---

## 🔧 Backend Configuration

Edit `backend/config.py` to customize:

```python
# Audio processing
SAMPLE_RATE = 22050          # Hz
AUDIO_DURATION = 10          # seconds
N_MELS = 128                 # mel spectrogram bands

# Video processing
VIDEO_HEIGHT = 224           # pixels
VIDEO_WIDTH = 224            # pixels
VIDEO_FRAME_RATE = 30        # fps

# Training
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001

# Ensemble weights
AUDIO_WEIGHT = 0.4
VIDEO_WEIGHT = 0.35
SENSOR_WEIGHT = 0.25

# Confidence threshold
CONFIDENCE_THRESHOLD = 0.6
```

---

## 🌐 Frontend Configuration

Edit `.env.local`:

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

For production:
```bash
NEXT_PUBLIC_API_BASE_URL=https://api.example.com/api
```

---

## 📊 Training Your Own Data

### 1. Data Collection

Organize training data:

```
backend/data/raw/
├── audio/
│   ├── healthy_lungs/
│   │   ├── sample_001.wav
│   │   ├── sample_002.wav
│   │   └── ...
│   ├── asthma/
│   ├── pneumonia/
│   ├── cough_dry/
│   ├── cough_wet/
│   ├── hantavirus/
│   └── bacterial_respiratory_disease/
│
├── video/
│   ├── healthy_lungs/
│   ├── asthma/
│   └── ...
│
└── sensor/
    └── sensor_data.json
```

### 2. Sensor Data Format

`backend/data/raw/sensor/sensor_data.json`:

```json
[
  {
    "condition": "asthma",
    "x": [0.1, 0.2, 0.15, ...],
    "y": [-0.05, -0.1, -0.08, ...],
    "z": [9.8, 9.7, 9.75, ...]
  }
]
```

### 3. Train Models

```bash
cd backend

# Generate synthetic data (for testing before real data)
python setup_data.py

# Train individual models
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
```

Models are saved to `backend/ml_models/weights/`

---

## 🔌 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```

### Multimodal Diagnosis
```bash
POST http://localhost:8000/api/diagnose
Content-Type: multipart/form-data

Parameters:
- audio_file: WAV audio (optional)
- video_file: MP4 video (optional)
- sensor_data: JSON string (optional)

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

### Single Modality
```bash
POST /api/diagnose/audio-only (audio_file)
POST /api/diagnose/video-only (video_file)
POST /api/diagnose/sensor-only (sensor_data)
```

---

## 🎯 Usage Workflow

### 1. Start Both Servers

**Terminal 1 - Backend:**
```bash
cd backend
python main.py
```

**Terminal 2 - Frontend:**
```bash
npm run dev
```

### 2. Open Application

Navigate to `http://localhost:3000`

### 3. Recording Data

Choose tab and record:
- **Audio**: Say "ahhh" or cough for 10-30 seconds
- **Video**: Show chest/breathing area for 10-30 seconds
- **Sensor**: Place device on chest, keep still

### 4. Submit for Diagnosis

Click "Get Diagnosis" to analyze

### 5. View Results

See:
- Predicted condition
- Confidence score
- Individual modality scores
- Severity level
- Medical recommendations

---

## 🧪 Testing

### Test with Synthetic Data

```bash
cd backend

# Generate test data
python setup_data.py

# Train with synthetic data
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py

# Models will be faster with synthetic data but less accurate
```

### Test API

```bash
# Check health
curl http://localhost:8000/health

# Check model status
curl http://localhost:8000/models/status

# View API docs
open http://localhost:8000/docs
```

### Test Frontend

```bash
# All recording should work
# Try each tab individually
# Test multimodal combination
# Verify results display correctly
```

---

## 📈 Model Performance

Expected accuracy with real training data:
- **Audio**: 75-85% (respiratory sounds distinctive)
- **Video**: 70-80% (visual patterns reliable)
- **Sensor**: 60-70% (vibration data less specific)
- **Ensemble**: 80-90% (combined predictions more robust)

Performance varies based on:
- Training data quality
- Patient population
- Recording conditions
- Model tuning

---

## 🔒 Deployment Considerations

### Security
- Use HTTPS in production
- Enable CORS properly
- Add authentication/authorization
- Validate all inputs
- Encrypt patient data

### Performance
- Use GPU for model inference
- Implement caching
- Consider load balancing
- Monitor API response times

### Compliance
- HIPAA considerations
- Data retention policies
- User consent handling
- Medical liability

### Database
- Store patient records
- Maintain audit logs
- Backup diagnostic results
- Privacy controls

---

## 🐛 Troubleshooting

### Backend Issues

**Models not found:**
```bash
python setup_data.py
python train_audio_model.py
python train_video_model.py
python train_sensor_model.py
```

**API port already in use:**
```bash
# Edit main.py and change port
python main.py --port 8001
```

**Out of memory during training:**
- Reduce BATCH_SIZE in config.py
- Use smaller dataset
- Train models separately

### Frontend Issues

**Cannot connect to backend:**
- Verify backend is running
- Check .env.local NEXT_PUBLIC_API_BASE_URL
- Check CORS configuration

**Microphone/camera permission denied:**
- Check browser permissions
- Use HTTPS (some browsers require it)
- Check browser console

**No sensor data:**
- Device may lack accelerometer
- Check browser support
- Grant device motion permissions

---

## 📚 Documentation

- **Backend**: See `backend/README.md`
- **Frontend**: See `FRONTEND.md`
- **Data Pipeline**: See `backend/data_pipeline/`
- **API**: See `http://localhost:8000/docs`

---

## 🎓 Educational Use

This system is designed for educational purposes:

✅ **Suitable for:**
- Learning AI/ML concepts
- Understanding medical diagnostics
- Exploring multimodal analysis
- Student projects

❌ **Not suitable for:**
- Clinical diagnosis
- Medical treatment decisions
- Patient monitoring
- Regulatory compliance

---

## 📝 Next Steps

1. **Collect Real Data**
   - Respiratory recordings from diverse patients
   - Multiple conditions and controls
   - High-quality audio/video

2. **Improve Models**
   - Fine-tune hyperparameters
   - Try different architectures
   - Implement data augmentation

3. **Enhance Frontend**
   - Add patient history
   - Export/share results
   - Multi-language support

4. **Integration**
   - Connect to medical records
   - Healthcare system APIs
   - Telemedicine platforms

---

## 📞 Support

For issues:
1. Check troubleshooting section
2. Review console/logs
3. Check backend/frontend documentation
4. Verify all dependencies installed

---

## 📄 License

This project is provided for educational purposes.

---

## ⚠️ Medical Disclaimer

**IMPORTANT:** This tool is for educational use only. It does not provide medical diagnosis or replace professional medical advice. Always consult with a qualified healthcare professional for medical concerns.

---

**Built with:** FastAPI, TensorFlow, React, Next.js, TypeScript, Tailwind CSS

**Status:** ✅ Ready for development and testing
