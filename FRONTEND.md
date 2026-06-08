# AI Medical Diagnostics System - Frontend

Complete Next.js frontend for respiratory disease diagnostics with audio, video, and sensor data capture.

## Features

### 🎙️ Audio Recording
- Real-time microphone capture
- Duration tracking
- Audio playback
- Format: WAV

### 🎥 Video Recording
- Live webcam capture
- Frame-rate tracking
- Video playback
- Format: MP4

### 📊 Sensor Data Collection
- Device accelerometer access
- 3-axis motion capture (X, Y, Z)
- Real-time data collection
- Feature extraction

### 🤖 AI Diagnosis
- Multimodal analysis (audio + video + sensor)
- Individual modality scoring
- Ensemble prediction with weighted voting
- Confidence scoring
- Severity classification

## Directory Structure

```
app/
├── page.tsx                    # Main diagnostic page
├── layout.tsx                  # Root layout
└── globals.css                 # Global styles

components/
├── medical/                    # Medical-specific components
│   ├── AudioRecorder.tsx       # Audio capture component
│   ├── VideoRecorder.tsx       # Video capture component
│   ├── SensorRecorder.tsx      # Sensor data collection
│   ├── DiagnosisResult.tsx     # Results display
│   ├── DiagnosticSystem.tsx    # Main diagnostic workflow
│   └── index.ts                # Component exports
│
└── ui/                         # Pre-existing UI components
    ├── button.tsx
    ├── card.tsx
    ├── tabs.tsx
    └── ... (other UI elements)

hooks/
├── useAudioRecorder.ts         # Audio recording hook
├── useVideoRecorder.ts         # Video recording hook
└── useSensorRecorder.ts        # Sensor data hook

lib/
├── config.ts                   # Configuration constants
├── api-client.ts               # API client functions
```

## Installation

```bash
# Install dependencies
npm install
# or
pnpm install

# Configure environment
# Create .env.local and set:
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

## Usage

### Start Development Server

```bash
npm run dev
```

Server runs on `http://localhost:3000`

### Build for Production

```bash
npm run build
npm start
```

## How It Works

### 1. Data Input
Users record or provide:
- **Audio**: 10-30 seconds of respiratory sounds
- **Video**: 10-30 seconds of chest movement
- **Sensor**: Device accelerometer data

### 2. Processing
Frontend processes media:
- **Audio**: Compressed to WAV format
- **Video**: Captured as MP4
- **Sensor**: Extracted as JSON with X, Y, Z axes

### 3. API Submission
Data is multipart form-encoded and sent to backend:
```
POST /api/diagnose
- audio_file: File
- video_file: File
- sensor_data: JSON string
```

### 4. Results Display
Backend returns diagnosis with:
- Predicted condition
- Overall confidence (0-1)
- Individual modality scores
- Severity level
- Medical recommendations

## Components Reference

### AudioRecorder
```tsx
<AudioRecorder />
```
Captures respiratory audio with recording timer and playback.

### VideoRecorder
```tsx
<VideoRecorder />
```
Captures video with live preview and recording controls.

### SensorRecorder
```tsx
<SensorRecorder />
```
Collects accelerometer data from device sensors.

### DiagnosisResult
```tsx
<DiagnosisResult result={diagnosisResponse} />
```
Displays diagnosis with confidence scores and severity indicators.

### DiagnosticSystem
```tsx
<DiagnosticSystem />
```
Complete workflow: input → analysis → results.

## Configuration

### Environment Variables

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

### Respiratory Conditions

The system can diagnose:
1. Healthy Lungs 🫁
2. Asthma ⚠️
3. Pneumonia 🚨
4. Dry Cough 😤
5. Wet Cough 😷
6. Hantavirus 🦠
7. Bacterial Respiratory Disease ⚠️

### Confidence Levels

- **Low**: 0% - 60%
- **Medium**: 60% - 80%
- **High**: 80% - 100%

## Hooks

### useAudioRecorder
```tsx
const {
  isRecording,
  audioUrl,
  audioBlob,
  duration,
  error,
  startRecording,
  stopRecording,
  clearRecording
} = useAudioRecorder();
```

### useVideoRecorder
```tsx
const {
  isRecording,
  videoUrl,
  videoBlob,
  videoRef,
  duration,
  error,
  startRecording,
  stopRecording,
  clearRecording
} = useVideoRecorder();
```

### useSensorRecorder
```tsx
const {
  isRecording,
  sensorData,
  duration,
  error,
  startRecording,
  stopRecording,
  clearRecording
} = useSensorRecorder();
```

## API Integration

### Diagnosis Endpoints

#### Multimodal Diagnosis
```typescript
await submitDiagnosis({
  audioFile?: File,
  videoFile?: File,
  sensorData?: { x: number[], y: number[], z: number[] }
});
```

#### Audio-Only
```typescript
await submitAudioDiagnosis(audioFile);
```

#### Video-Only
```typescript
await submitVideoDiagnosis(videoFile);
```

#### Sensor-Only
```typescript
await submitSensorDiagnosis(sensorData);
```

## Response Format

```json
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

## Browser Compatibility

### Required APIs
- **getUserMedia**: Audio and video capture
- **DeviceMotionEvent**: Accelerometer sensor access
- **MediaRecorder**: Audio/video encoding
- **Blob/FormData**: File upload

### Tested On
- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

## Tips for Best Results

1. **Audio Recording**
   - Use quiet environment
   - Hold microphone close to mouth/chest
   - Record breathing and coughing patterns
   - Minimum 10 seconds

2. **Video Recording**
   - Good lighting
   - Steady camera
   - Visible chest/breathing
   - Minimum 10 seconds

3. **Sensor Data**
   - Place device on chest
   - Record during regular breathing
   - Minimize hand movement
   - Device must support motion sensors

4. **Multi-Modal Analysis**
   - Combine all three modalities for best accuracy
   - Multiple modalities increase confidence
   - Single modality still works but less reliable

## Troubleshooting

### "Permission Denied" Errors
- Check browser permissions for microphone/camera
- Ensure HTTPS (for some browsers)
- Allow device motion access when prompted

### Audio/Video Not Recording
- Verify browser supports MediaRecorder API
- Check microphone/camera hardware
- Try a different browser

### Sensor Data Not Capturing
- Device may not have accelerometer
- Check if permissions are granted
- Some browsers/devices don't support DeviceMotion

### API Connection Errors
- Verify backend is running on http://localhost:8000
- Check NEXT_PUBLIC_API_BASE_URL environment variable
- Ensure CORS is enabled on backend

## Security & Privacy

- No data is stored on client after submission
- All uploads are temporary
- Audio/video data is sent over network (use HTTPS in production)
- Sensor data is JSON, not actual device raw data

## Legal Notice

⚠️ **For Educational Use Only**

This tool provides AI-assisted health insights and is not intended to:
- Replace professional medical advice
- Provide medical diagnosis
- Recommend treatment
- Be used for clinical purposes

Always consult a qualified healthcare professional for medical concerns.

## Next Steps

1. **Production Deployment**
   - Switch backend to production URL
   - Enable HTTPS
   - Set up CORS properly
   - Add authentication/authorization

2. **Medical Features**
   - Patient data storage
   - Diagnostic history
   - Export results
   - Multi-language support

3. **Enhancement**
   - Real model training data
   - Improved UI/UX
   - Analytics dashboard
   - Mobile app

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review backend logs
3. Check browser console for errors
4. Verify all dependencies are installed

---

Built with Next.js, React, TypeScript, and Tailwind CSS.
