// API configuration
export const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000/api';

export const API_ENDPOINTS = {
  diagnose: `${API_BASE_URL}/diagnose`,
  // single-modality routes exist only on the native C++ server (native/avchon_server)
  diagnoseAudioOnly: `${API_BASE_URL}/diagnose/audio-only`,
  diagnoseVideoOnly: `${API_BASE_URL}/diagnose/video-only`,
  diagnoseSensorOnly: `${API_BASE_URL}/diagnose/sensor-only`,
};

export type Severity = 'low' | 'medium' | 'high' | 'critical';

export interface ConditionInfo {
  name: string;
  description: string;
  severity: Severity;
  icon: string;
  /** Diagnoses the class was built from (backend classes only) */
  includes?: string[];
}

/** Classes returned by the Python backend (backend/config.py → LUNG_SOUND_CLASSES) */
export const RESPIRATORY_CONDITIONS: Record<string, ConditionInfo> = {
  healthy_lungs: {
    name: 'Healthy Lungs',
    description: 'No pattern of chronic disease or acute infection detected in the breath sounds',
    severity: 'low',
    icon: '🫁',
  },
  chronic_respiratory_disease: {
    name: 'Chronic Respiratory Disease',
    description: 'Breath sounds resemble long-term airway or lung disease',
    severity: 'medium',
    icon: '⚠️',
    includes: ['COPD', 'Bronchiectasis', 'Asthma'],
  },
  acute_respiratory_infection: {
    name: 'Acute Respiratory Infection',
    description: 'Breath sounds resemble a current chest or airway infection',
    severity: 'high',
    icon: '🚨',
    includes: ['Pneumonia', 'Bronchitis', 'Bronchiolitis', 'Upper / lower respiratory tract infection'],
  },
};

/**
 * Original 7 classes, still returned by the native C++ server (native/avchon_server).
 * Kept so its results display correctly.
 */
export const LEGACY_CONDITIONS: Record<string, ConditionInfo> = {
  asthma: { name: 'Asthma', description: 'Chronic inflammatory airway disease', severity: 'medium', icon: '⚠️' },
  pneumonia: { name: 'Pneumonia', description: 'Lung infection with inflammation', severity: 'high', icon: '🚨' },
  cough_dry: { name: 'Dry Cough', description: 'Persistent cough without mucus', severity: 'low', icon: '😤' },
  cough_wet: { name: 'Wet Cough', description: 'Cough with mucus/phlegm', severity: 'medium', icon: '😷' },
  hantavirus: { name: 'Hantavirus', description: 'Severe viral respiratory disease', severity: 'critical', icon: '🦠' },
  bacterial_respiratory_disease: {
    name: 'Bacterial Infection',
    description: 'Bacterial respiratory disease',
    severity: 'high',
    icon: '⚠️',
  },
};

export function getConditionInfo(key: string | null | undefined): ConditionInfo | undefined {
  if (!key) return undefined;
  return RESPIRATORY_CONDITIONS[key] ?? LEGACY_CONDITIONS[key];
}

/** Cough-type finding returned when audio_type=cough */
export const COUGH_TYPES: Record<string, { name: string; description: string; icon: string }> = {
  cough_dry: {
    name: 'Dry cough',
    description: 'Sounds like a cough without mucus, such as from irritation or a viral infection',
    icon: '😤',
  },
  cough_wet: {
    name: 'Wet cough',
    description: 'Sounds like a cough bringing up mucus or phlegm',
    icon: '😷',
  },
};

/** What the user is recording on the Audio tab; sent to the backend as audio_type */
export const AUDIO_TYPES = {
  lung: {
    label: 'Breathing',
    hint: 'Record 20–30 seconds of slow, deep breathing, or upload a stethoscope recording',
  },
  cough: {
    label: 'Cough',
    hint: 'Record a few natural coughs (up to 10 seconds) with little background noise',
  },
} as const;

export type AudioType = keyof typeof AUDIO_TYPES;

export const CONFIDENCE_LEVELS = {
  low: { min: 0, max: 0.6, label: 'Low', color: 'bg-yellow-500' },
  medium: { min: 0.6, max: 0.8, label: 'Medium', color: 'bg-orange-500' },
  high: { min: 0.8, max: 1, label: 'High', color: 'bg-green-500' },
};
