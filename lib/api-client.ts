// API client
import { API_ENDPOINTS, type AudioType } from './config';

export interface SensorPayload {
  x: number[];
  y: number[];
  z: number[];
}

export interface DiagnosisRequest {
  audioFile?: Blob;
  /** Name sent with the audio; its extension tells the backend how to decode it */
  audioFileName?: string;
  /** 'lung' (breathing → diagnosis) or 'cough' (→ dry/wet cough type) */
  audioType?: AudioType;
  videoFile?: Blob;
  sensorData?: SensorPayload;
}

export interface AdventitiousFinding {
  max_probability: number;
  fraction_of_recording: number;
}

export interface CoughTypeFinding {
  type: string; // 'cough_dry' | 'cough_wet'
  confidence: number;
  wet_probability?: number | null;
  coughs_detected?: number | null;
  mock?: boolean;
}

export interface DiagnosisFindings {
  cough_type?: CoughTypeFinding;
  crackles?: AdventitiousFinding;
  wheezes?: AdventitiousFinding;
  adventitious_sounds_note?: string;
}

export interface DiagnosisResponse {
  success: boolean;
  /** null for a cough-only request: the cough model describes the cough, it does not diagnose */
  prediction: string | null;
  confidence: number | null;
  class_scores?: Record<string, number>;
  modalities_used?: string[];
  modalities_skipped?: string[];
  /** true when no trained model was available and the scores are placeholders */
  mock?: boolean;
  findings?: DiagnosisFindings;
  scores: {
    audio?: number | null;
    video?: number | null;
    sensor?: number | null;
  };
}

export interface ModalityPrediction {
  condition: string;
  confidence: number;
  scores: number[];
  modality: string;
}

function fileName(blob: Blob, given: string | undefined, fallbackBase: string): string {
  if (given) return given;
  if (blob instanceof File && blob.name) return blob.name;
  const t = blob.type;
  const ext = t.includes('ogg') ? 'ogg' : t.includes('mp4') ? (fallbackBase === 'video' ? 'mp4' : 'm4a') : t.includes('wav') ? 'wav' : 'webm';
  return `${fallbackBase}.${ext}`;
}

async function postForm(url: string, formData: FormData): Promise<DiagnosisResponse> {
  let response: Response;
  try {
    response = await fetch(url, { method: 'POST', body: formData });
  } catch {
    throw new Error('Could not reach the diagnosis server. Is the backend running?');
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(`API error (${response.status}): ${detail}`);
  }
  return response.json();
}

export async function submitDiagnosis(request: DiagnosisRequest): Promise<DiagnosisResponse> {
  const formData = new FormData();

  if (request.audioFile) {
    formData.append('audio_file', request.audioFile, fileName(request.audioFile, request.audioFileName, 'recording'));
    formData.append('audio_type', request.audioType ?? 'lung');
  }

  if (request.videoFile) {
    formData.append('video_file', request.videoFile, fileName(request.videoFile, undefined, 'video'));
  }

  if (request.sensorData) {
    formData.append('sensor_data', JSON.stringify(request.sensorData));
  }

  return postForm(API_ENDPOINTS.diagnose, formData);
}

// The three single-modality helpers below call routes served only by the native
// C++ server (native/avchon_server). The Python backend uses submitDiagnosis.

export async function submitAudioDiagnosis(audioFile: File): Promise<DiagnosisResponse> {
  const formData = new FormData();
  formData.append('audio_file', audioFile);
  return postForm(API_ENDPOINTS.diagnoseAudioOnly, formData);
}

export async function submitVideoDiagnosis(videoFile: File): Promise<DiagnosisResponse> {
  const formData = new FormData();
  formData.append('video_file', videoFile);
  return postForm(API_ENDPOINTS.diagnoseVideoOnly, formData);
}

export async function submitSensorDiagnosis(sensorData: SensorPayload): Promise<DiagnosisResponse> {
  const formData = new FormData();
  formData.append('sensor_data', JSON.stringify(sensorData));
  return postForm(API_ENDPOINTS.diagnoseSensorOnly, formData);
}
