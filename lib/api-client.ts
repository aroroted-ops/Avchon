// API client
import { API_ENDPOINTS } from './config';

export interface DiagnosisRequest {
  audioFile?: File;
  videoFile?: File;
  sensorData?: {
    x: number[];
    y: number[];
    z: number[];
  };
}

export interface DiagnosisResponse {
  success: boolean;
  prediction: string;
  confidence: number;
  scores: {
    audio: number | null;
    video: number | null;
    sensor: number | null;
  };
}

export interface ModalityPrediction {
  condition: string;
  confidence: number;
  scores: number[];
  modality: string;
}

export async function submitDiagnosis(request: DiagnosisRequest): Promise<DiagnosisResponse> {
  const formData = new FormData();

  if (request.audioFile) {
    formData.append('audio_file', request.audioFile);
  }

  if (request.videoFile) {
    formData.append('video_file', request.videoFile);
  }

  if (request.sensorData) {
    formData.append('sensor_data', JSON.stringify(request.sensorData));
  }

  const response = await fetch(API_ENDPOINTS.diagnose, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}

export async function submitAudioDiagnosis(audioFile: File): Promise<DiagnosisResponse> {
  const formData = new FormData();
  formData.append('audio_file', audioFile);

  const response = await fetch(API_ENDPOINTS.diagnoseAudioOnly, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}

export async function submitVideoDiagnosis(videoFile: File): Promise<DiagnosisResponse> {
  const formData = new FormData();
  formData.append('video_file', videoFile);

  const response = await fetch(API_ENDPOINTS.diagnoseVideoOnly, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}

export async function submitSensorDiagnosis(sensorData: {
  x: number[];
  y: number[];
  z: number[];
}): Promise<DiagnosisResponse> {
  const formData = new FormData();
  formData.append('sensor_data', JSON.stringify(sensorData));

  const response = await fetch(API_ENDPOINTS.diagnoseSensorOnly, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(`API error: ${response.statusText}`);
  }

  return response.json();
}
