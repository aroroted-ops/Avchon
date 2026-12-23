# Avchon — Frontend Documentation

Next.js 16 + React 19 web app (`RespiAI`) that records audio, video and motion-sensor data, sends it to the backend and shows the result.

---

## Tech stack

- **Framework:** Next.js `16.2.6` (App Router), React 19, TypeScript `5.7.3`
- **Styling:** Tailwind CSS v4 (`@tailwindcss/postcss`, `app/globals.css`), `tw-animate-css`
- **UI:** Radix / shadcn primitives (`components/ui/`), `lucide-react`, `recharts`, `sonner`
- **AI route:** `ai` (`^6.0.193`) + `zod` in `app/api/diagnose/route.ts`, via the Vercel AI Gateway
- **Package manager:** pnpm 9 (`pnpm-lock.yaml`, lockfile v9)

---

## Features

1. **Audio** (`AudioRecorder`, `useAudioRecorder`):
   - **Microphone:** captured with `MediaRecorder` in the browser's own format (webm/ogg/mp4; the backend decodes these with ffmpeg). Noise suppression and auto gain are switched off so breath sounds survive.
   - **Upload:** any audio file (wav, webm, ogg, m4a, mp3, flac), for example a digital stethoscope recording.
   - **Breathing / Cough switch:** sent as `audio_type`. Breathing (`lung`) gives the diagnosis plus crackle/wheeze findings; Cough gives the dry/wet cough type.
2. **Video recording** (`VideoRecorder`, `useVideoRecorder`): webcam preview, recording, playback.
3. **Motion sensor** (`SensorRecorder`, `useSensorRecorder`): `DeviceMotionEvent` accelerometer x/y/z (phones; needs HTTPS or localhost).
4. **Diagnosis** (`DiagnosticSystem` → `DiagnosisResult`): sends any combination of the three inputs to the backend as `multipart/form-data`. The results view shows:
   - the predicted condition, its confidence, and every class's score;
   - the cough type (dry/wet probability, number of coughs);
   - crackle/wheeze findings, marked experimental;
   - which inputs were skipped, a warning when the result is a placeholder (`mock`), and a research-use disclaimer.

   `DiagnosticSystem` owns the three recorder hooks and passes them to the recorder components as `recorder` props, so it can submit what they captured.
5. **AI assessment** (optional; `results-dashboard.tsx` → `app/api/diagnose/route.ts`): sends a `DiagnosticSession` (questionnaire, findings, vitals) to an LLM for a structured, educational summary.

---

## Directory structure

```
app/
├── page.tsx                     # Main page (DiagnosticSystem)
├── layout.tsx                   # Root layout, fonts, Vercel Analytics in production
├── globals.css
└── api/diagnose/route.ts        # Optional AI assessment endpoint (Next.js server route)

components/
├── medical/
│   ├── AudioRecorder.tsx, VideoRecorder.tsx, SensorRecorder.tsx
│   ├── DiagnosisResult.tsx      # Result display
│   ├── DiagnosticSystem.tsx     # Tabbed workflow; calls submitDiagnosis()
│   └── index.ts
├── ui/                          # Radix / shadcn primitives
├── audio-analyzer.tsx, video-analyzer.tsx, sensor-input.tsx,
│   patient-questionnaire.tsx, results-dashboard.tsx   # intake + AI assessment views
└── theme-provider.tsx

hooks/   useAudioRecorder.ts, useVideoRecorder.ts, useSensorRecorder.ts, use-mobile.ts, use-toast.ts
lib/     config.ts, api-client.ts, diagnostic-context.tsx, types.ts, utils.ts
```

---

## Running

```bash
pnpm install
pnpm dev            # http://localhost:3000
pnpm lint
pnpm build && pnpm start
```

`.env.local`:

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api   # backend; default if unset
AI_GATEWAY_API_KEY=...                               # only for the AI assessment route
```

The backend must be running (`backend/main.py`, or the native `avchon_server`). By default it accepts browser calls from `http://localhost:3000` and `:3001` (`CORS_ORIGINS`).

### Docker

`Dockerfile.frontend` builds a standalone Next.js server, with `NEXT_OUTPUT=standalone` set only during the Docker build. `NEXT_PUBLIC_API_BASE_URL` is compiled into the browser bundle, so it is a **build argument**.

The default is `/backend/api`. That path works behind the bundled nginx and the Kubernetes ingress, which route `/backend/*` to the backend on the same origin.

```bash
make build-frontend NEXT_PUBLIC_API_BASE_URL=/backend/api
```

See [DEPLOYMENT.md](DEPLOYMENT.md).

---

## API integration (`lib/api-client.ts`)

| Function | Request | Served by |
|---|---|---|
| `submitDiagnosis({audioFile, audioFileName, audioType, videoFile, sensorData})` | `POST ${API_BASE_URL}/diagnose` | Python backend and native server |
| `submitAudioDiagnosis`, `submitVideoDiagnosis`, `submitSensorDiagnosis` | `POST …/diagnose/audio-only`, `/video-only`, `/sensor-only` | **native server only** (not used by the UI) |

`DiagnosticSystem` uses `submitDiagnosis`. It sends the audio with a file name whose extension matches the real format (for example `recording.webm`), plus `audio_type` from the Breathing / Cough switch. Server errors are shown with the backend's `detail` message.

Backend response (`DiagnosisResponse` in `lib/api-client.ts`):

```json
{
  "success": true,
  "prediction": "healthy_lungs",
  "confidence": 0.97,
  "class_scores": {"healthy_lungs": 0.97, "chronic_respiratory_disease": 0.02, "acute_respiratory_infection": 0.01},
  "modalities_used": ["audio"],
  "modalities_skipped": ["sensor"],
  "mock": false,
  "findings": {"crackles": {...}, "wheezes": {...}},
  "scores": {"audio": 0.97, "video": null, "sensor": null}
}
```

A cough-only request returns `"prediction": null` and `findings.cough_type` (`type`, `confidence`, `wet_probability`, `coughs_detected`); the results view then leads with the cough type.

---

## Configuration (`lib/config.ts`)

- `API_BASE_URL`: `process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000/api'`
- `API_ENDPOINTS`: `diagnose`, `diagnoseAudioOnly`, `diagnoseVideoOnly`, `diagnoseSensorOnly`
- `RESPIRATORY_CONDITIONS`: display metadata for the backend's 3 classes (`healthy_lungs`, `chronic_respiratory_disease`, `acute_respiratory_infection`), with the diagnoses each covers
- `LEGACY_CONDITIONS`: the original 7 classes, still returned by the native C++ server; `getConditionInfo()` looks in both
- `COUGH_TYPES`: `cough_dry`, `cough_wet`
- `AUDIO_TYPES`: labels and recording hints for the Breathing / Cough switch
- `CONFIDENCE_LEVELS`:

| Level | Range | Colour |
|---|---|---|
| Low | 0–0.6 | `bg-yellow-500` |
| Medium | 0.6–0.8 | `bg-orange-500` |
| High | 0.8–1.0 | `bg-green-500` |

---

## Optional AI assessment route (`app/api/diagnose/route.ts`)

This is a Next.js server route at `/api/diagnose` on the **frontend's own origin**. Don't confuse it with the backend's `/api/diagnose`.

- **Model:** calls `anthropic/claude-sonnet-4.6` through the Vercel AI Gateway with `generateText` + `Output.object` (Zod schema).
- **Output:** a structured, educational assessment: possible conditions, urgency, recommendations and limitations.
- **Requirement:** `AI_GATEWAY_API_KEY` at runtime. In Kubernetes it comes from the optional secret `avchon-frontend-secrets`.

---

## Hooks

```tsx
const { isRecording, audioUrl, audioBlob, duration, error, startRecording, stopRecording, clearRecording } = useAudioRecorder();
const { isRecording, videoUrl, videoBlob, videoRef, duration, error, startRecording, stopRecording, clearRecording } = useVideoRecorder();
const { isRecording, sensorData, duration, error, startRecording, stopRecording, clearRecording } = useSensorRecorder();
```

---

## Browser requirements

`navigator.mediaDevices.getUserMedia`, `MediaRecorder`, `DeviceMotionEvent`, `FormData` and `fetch`. Capture APIs need a secure context (HTTPS or localhost).

The bundled nginx sends `Permissions-Policy: microphone=(self), camera=(self), accelerometer=(self), gyroscope=(self)`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| API connection errors | Check the backend is running and `NEXT_PUBLIC_API_BASE_URL`. In Docker open http://localhost, not :3000 |
| CORS error in the console | Add the frontend origin to the backend's `CORS_ORIGINS` |
| Permission denied | Allow mic/camera; use localhost or HTTPS |
| No sensor data | Use a phone over HTTPS |
| Port 3000 in use | Grafana now uses 3001 in Docker Compose; stop other servers on 3000 or run `pnpm dev -- -p 3002` |

---

## Legal notice

For educational use only. Does not provide medical diagnosis or replace professional medical advice.
