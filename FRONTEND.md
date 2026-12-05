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

1. **Audio recording** (`AudioRecorder`, `useAudioRecorder`): microphone capture with `MediaRecorder`, timer, playback, re-record. Browsers record webm/ogg; the backend decodes these with ffmpeg.
2. **Video recording** (`VideoRecorder`, `useVideoRecorder`): webcam preview, recording, playback.
3. **Motion sensor** (`SensorRecorder`, `useSensorRecorder`): `DeviceMotionEvent` accelerometer x/y/z (phones; needs HTTPS or localhost).
4. **Diagnosis** (`DiagnosticSystem` → `DiagnosisResult`): sends any combination of the three inputs to the backend as `multipart/form-data` and shows prediction, confidence and per-modality scores.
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
| `submitDiagnosis({audioFile, videoFile, sensorData})` | `POST ${API_BASE_URL}/diagnose` | Python backend and native server |
| `submitAudioDiagnosis`, `submitVideoDiagnosis`, `submitSensorDiagnosis` | `POST …/diagnose/audio-only`, `/video-only`, `/sensor-only` | **native server only** (not used by the UI) |

`DiagnosticSystem` uses `submitDiagnosis`. Recorded audio is sent without `audio_type`, so the backend treats it as a **lung / breathing recording**. The cough model (`audio_type=cough`) is not yet reachable from the UI.

Backend response (fields the UI reads are `prediction`, `confidence`, `scores`):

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

### Known gaps with the current backend

| Gap | Effect | Fix |
|---|---|---|
| `lib/config.ts` → `RESPIRATORY_CONDITIONS` lists the original 7 classes | The 3 backend classes (`chronic_respiratory_disease`, `acute_respiratory_infection`) have no display name or severity | Replace with the backend classes |
| `DiagnosisResponse` type lacks `class_scores`, `findings`, `mock`, `modalities_*` | Crackle/wheeze findings and "mock" warnings are not shown | Extend the type and `DiagnosisResult` |
| No cough recording mode | Dry/wet model unused by the UI | Add a cough option that sends `audio_type=cough` |

---

## Configuration (`lib/config.ts`)

- `API_BASE_URL`: `process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000/api'`
- `API_ENDPOINTS`: `diagnose`, `diagnoseAudioOnly`, `diagnoseVideoOnly`, `diagnoseSensorOnly`
- `RESPIRATORY_CONDITIONS`: display metadata, currently the 7 legacy classes (see above)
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
