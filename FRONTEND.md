# AI Medical Diagnostics System — Frontend Documentation

Next.js 16 + React 19 frontend (`RespiAI`) for respiratory condition diagnostics with audio, video, and sensor data capture.

---

## Tech Stack

- **Framework**: Next.js `16.2.6` (App Router)
- **UI**: React `19`, TypeScript `5.7.3`
- **Styling**: Tailwind CSS v4 (`@tailwindcss/postcss`, `postcss.config.mjs`, `app/globals.css`), `tw-animate-css`
- **Components & Charts**: Radix UI primitives (`components/ui/`), `lucide-react`, `recharts`, `sonner`
- **AI SDK Route**: `ai` (`^6.0.193`) + `zod` (`^3.24.1`) in `app/api/diagnose/route.ts`

---

## Features

### 1. Audio Recording (`AudioRecorder`)
- Real-time microphone capture via `MediaRecorder` (`getUserMedia`)
- Duration timer and playback preview
- Clear / re-record support

### 2. Video Recording (`VideoRecorder`)
- Live webcam preview and video recording
- Duration tracking and playback
- Clear / re-record support

### 3. Sensor Data Collection (`SensorRecorder`)
- Browser `DeviceMotionEvent` accelerometer capture across 3 axes (`x`, `y`, `z`)
- Sample count / duration feedback

### 4. Multimodal Diagnosis (`DiagnosticSystem` + `DiagnosisResult`)
- Submits any combination of audio, video, and sensor data via `multipart/form-data`
- Displays predicted condition, confidence score, per-modality scores, severity badge, and recommendations

---

## Directory Structure

```
app/
├── page.tsx                        # Main RespiAI page (renders DiagnosticSystem)
├── layout.tsx                      # Root layout & font/analytics setup
├── globals.css                     # Tailwind CSS v4 global styles
└── api/diagnose/route.ts           # Optional Next.js AI SDK diagnostic endpoint

components/
├── medical/                        # Primary RespiAI components
│   ├── AudioRecorder.tsx           # Microphone capture component
│   ├── VideoRecorder.tsx           # Webcam capture component
│   ├── SensorRecorder.tsx          # Accelerometer capture component
│   ├── DiagnosisResult.tsx         # Diagnosis results & confidence visualization
│   ├── DiagnosticSystem.tsx        # Main tabbed workflow orchestrator
│   └── index.ts                    # Barrel exports
├── ui/                             # Radix / shadcn UI components
├── audio-analyzer.tsx              # Supporting audio analysis UI
├── video-analyzer.tsx              # Supporting video analysis UI
├── sensor-input.tsx                # Supporting vital signs input UI
├── patient-questionnaire.tsx       # Patient demographics & symptom intake
├── results-dashboard.tsx           # AI assessment dashboard
└── theme-provider.tsx              # Light/dark theme wrapper

hooks/
├── useAudioRecorder.ts             # Audio recording state & MediaRecorder logic
├── useVideoRecorder.ts             # Video recording state & stream preview
├── useSensorRecorder.ts            # DeviceMotionEvent accelerometer hook
├── use-mobile.ts                   # Viewport breakpoint helper
└── use-toast.ts                    # Toast helper

lib/
├── config.ts                       # API_BASE_URL, API_ENDPOINTS, RESPIRATORY_CONDITIONS, CONFIDENCE_LEVELS
├── api-client.ts                   # submitDiagnosis, submitAudioDiagnosis, submitVideoDiagnosis, submitSensorDiagnosis
├── diagnostic-context.tsx          # Context provider for DiagnosticSession workflow
├── types.ts                        # TypeScript interfaces for sessions, symptoms, vitals, assessments
└── utils.ts                        # Class-name merge helper (cn)
```

---

## Installation & Running

```bash
# Install dependencies
pnpm install
# or: npm install

# Configure .env.local at project root
# NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api

# Start development server (http://localhost:3000)
pnpm dev

# Lint and production build
pnpm lint
pnpm build
pnpm start
```

> Make sure a compatible backend is running on port `8000` (either `backend/main.py` or `native/build/avchon_server`).

---

## Configuration (`lib/config.ts`)

### Environment Variable

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api
```

Defaults to `'http://localhost:8000/api'` if unset.

### Respiratory Conditions (`RESPIRATORY_CONDITIONS`)

| Key | Display Name | Severity | Icon |
|-----|--------------|----------|------|
| `healthy_lungs` | Healthy Lungs | `low` | 🫁 |
| `asthma` | Asthma | `medium` | ⚠️ |
| `pneumonia` | Pneumonia | `high` | 🚨 |
| `cough_dry` | Dry Cough | `low` | 😤 |
| `cough_wet` | Wet Cough | `medium` | 😷 |
| `hantavirus` | Hantavirus | `critical` | 🦠 |
| `bacterial_respiratory_disease` | Bacterial Infection | `high` | ⚠️ |

### Confidence Levels (`CONFIDENCE_LEVELS`)

- **Low**: `0` – `0.6` (`bg-yellow-500`)
- **Medium**: `0.6` – `0.8` (`bg-orange-500`)
- **High**: `0.8` – `1.0` (`bg-green-500`)

---

## Hooks Reference

### `useAudioRecorder`
```tsx
const {
  isRecording,
  audioUrl,
  audioBlob,
  duration,
  error,
  startRecording,
  stopRecording,
  clearRecording,
} = useAudioRecorder();
```

### `useVideoRecorder`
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
  clearRecording,
} = useVideoRecorder();
```

### `useSensorRecorder`
```tsx
const {
  isRecording,
  sensorData,
  duration,
  error,
  startRecording,
  stopRecording,
  clearRecording,
} = useSensorRecorder();
```

---

## API Integration (`lib/api-client.ts`)

`lib/api-client.ts` sends `FormData` requests to `API_ENDPOINTS`:

- `submitDiagnosis({ audioFile, videoFile, sensorData })` → `POST ${API_BASE_URL}/diagnose`
- `submitAudioDiagnosis(audioFile)` → `POST ${API_BASE_URL}/diagnose/audio-only`
- `submitVideoDiagnosis(videoFile)` → `POST ${API_BASE_URL}/diagnose/video-only`
- `submitSensorDiagnosis(sensorData)` → `POST ${API_BASE_URL}/diagnose/sensor-only`

Expected response shape (`DiagnosisResponse`):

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

### Optional Next.js App Router AI Endpoint (`app/api/diagnose/route.ts`)

In addition to the Python/native FastAPI backends, `app/api/diagnose/route.ts` implements `POST /api/diagnose` inside Next.js using the Vercel AI SDK (`generateText` with `Output.object({ schema: aiAssessmentSchema })` and `anthropic/claude-sonnet-4.6`) to generate structured clinical-style educational assessments from a `DiagnosticSession` JSON payload (`{ session }`).

---

## Browser Compatibility

Required Web APIs:
- `navigator.mediaDevices.getUserMedia` (audio/video capture)
- `MediaRecorder` (media encoding)
- `DeviceMotionEvent` (mobile/device accelerometer access)
- `FormData` & `Fetch` API

---

## Troubleshooting

- **API Connection Errors**: Ensure `backend/main.py` or `native/build/avchon_server` is listening on `http://localhost:8000` and verify `NEXT_PUBLIC_API_BASE_URL` in `.env.local`.
- **Permission Denied**: Allow microphone/camera permissions in the browser; use `localhost` or HTTPS.
- **No Sensor Data**: Desktop devices generally lack accelerometers; test on a mobile browser or send synthetic sensor JSON directly to the API.
- **Port 3000 In Use**: If running Docker Compose Grafana on port `3000`, start Next.js on another port (`pnpm dev -- -p 3001`).

---

## Legal Notice

**For Educational Use Only.** Does not provide medical diagnosis or replace professional medical advice.
