// API configuration
export const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000/api';

export const API_ENDPOINTS = {
  diagnose: `${API_BASE_URL}/diagnose`,
  diagnoseAudioOnly: `${API_BASE_URL}/diagnose/audio-only`,
  diagnoseVideoOnly: `${API_BASE_URL}/diagnose/video-only`,
  diagnoseSensorOnly: `${API_BASE_URL}/diagnose/sensor-only`,
};

export const RESPIRATORY_CONDITIONS = {
  healthy_lungs: {
    name: 'Healthy Lungs',
    description: 'Normal respiratory function',
    severity: 'low',
    icon: '🫁',
  },
  asthma: {
    name: 'Asthma',
    description: 'Chronic inflammatory airway disease',
    severity: 'medium',
    icon: '⚠️',
  },
  pneumonia: {
    name: 'Pneumonia',
    description: 'Lung infection with inflammation',
    severity: 'high',
    icon: '🚨',
  },
  cough_dry: {
    name: 'Dry Cough',
    description: 'Persistent cough without mucus',
    severity: 'low',
    icon: '😤',
  },
  cough_wet: {
    name: 'Wet Cough',
    description: 'Cough with mucus/phlegm',
    severity: 'medium',
    icon: '😷',
  },
  hantavirus: {
    name: 'Hantavirus',
    description: 'Severe viral respiratory disease',
    severity: 'critical',
    icon: '🦠',
  },
  bacterial_respiratory_disease: {
    name: 'Bacterial Infection',
    description: 'Bacterial respiratory disease',
    severity: 'high',
    icon: '⚠️',
  },
};

export const CONFIDENCE_LEVELS = {
  low: { min: 0, max: 0.6, label: 'Low', color: 'bg-yellow-500' },
  medium: { min: 0.6, max: 0.8, label: 'Medium', color: 'bg-orange-500' },
  high: { min: 0.8, max: 1, label: 'High', color: 'bg-green-500' },
};
