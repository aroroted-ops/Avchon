export interface PatientData {
  id: string
  age: number
  gender: 'male' | 'female' | 'other'
  smoker: boolean
  smokingYears?: number
  medicalHistory: string[]
  currentMedications: string[]
  symptoms: SymptomData
  vitalSigns: VitalSigns
}

export interface SymptomData {
  cough: {
    present: boolean
    type?: 'dry' | 'wet' | 'productive'
    duration?: string
    frequency?: 'occasional' | 'frequent' | 'constant'
    worsensAtNight?: boolean
  }
  breathingDifficulty: {
    present: boolean
    severity?: 'mild' | 'moderate' | 'severe'
    atRest?: boolean
    withActivity?: boolean
  }
  chestPain: {
    present: boolean
    location?: string
    type?: 'sharp' | 'dull' | 'pressure'
    worsensWithBreathing?: boolean
  }
  wheezing: {
    present: boolean
    timing?: 'inspiration' | 'expiration' | 'both'
  }
  fever: {
    present: boolean
    temperature?: number
    duration?: string
  }
  fatigue: {
    present: boolean
    severity?: 'mild' | 'moderate' | 'severe'
  }
  otherSymptoms: string[]
}

export interface VitalSigns {
  heartRate?: number
  respiratoryRate?: number
  oxygenSaturation?: number
  temperature?: number
  bloodPressure?: {
    systolic: number
    diastolic: number
  }
}

export interface AudioAnalysisResult {
  id: string
  timestamp: Date
  duration: number
  audioType: 'breathing' | 'cough' | 'speech'
  waveformData: number[]
  findings: AudioFinding[]
  confidence: number
}

export interface AudioFinding {
  type: 'wheeze' | 'crackle' | 'stridor' | 'rhonchi' | 'normal' | 'cough_pattern'
  location?: string
  severity?: 'mild' | 'moderate' | 'severe'
  confidence: number
  description: string
}

export interface VideoAnalysisResult {
  id: string
  timestamp: Date
  duration: number
  findings: VideoFinding[]
  respiratoryRate?: number
  breathingPattern?: 'normal' | 'labored' | 'shallow' | 'rapid' | 'irregular'
  chestExpansion?: 'symmetric' | 'asymmetric' | 'limited'
  confidence: number
}

export interface VideoFinding {
  type: 'accessory_muscle_use' | 'nasal_flaring' | 'cyanosis' | 'pursed_lip_breathing' | 'normal'
  severity?: 'mild' | 'moderate' | 'severe'
  confidence: number
  description: string
}

export interface SensorData {
  timestamp: Date
  pulseOximetry?: {
    spo2: number
    pulseRate: number
    perfusionIndex?: number
  }
  temperature?: {
    value: number
    unit: 'celsius' | 'fahrenheit'
  }
  peakFlowMeter?: {
    value: number
    unit: 'L/min'
    predicted?: number
    percentPredicted?: number
  }
}

export interface DiagnosticResult {
  id: string
  timestamp: Date
  patientData: PatientData
  audioAnalysis?: AudioAnalysisResult[]
  videoAnalysis?: VideoAnalysisResult[]
  sensorData?: SensorData[]
  aiAssessment: AIAssessment
}

export interface AIAssessment {
  summary: string
  possibleConditions: PossibleCondition[]
  urgencyLevel: 'routine' | 'soon' | 'urgent' | 'emergency'
  recommendations: string[]
  followUpSuggestions: string[]
  limitations: string[]
  confidence: number
}

export interface PossibleCondition {
  name: string
  icd10Code?: string
  probability: number
  supportingFindings: string[]
  differentialConsiderations: string[]
}

export interface DiagnosticSession {
  id: string
  startTime: Date
  status: 'questionnaire' | 'audio' | 'video' | 'sensors' | 'analyzing' | 'complete'
  patientData?: Partial<PatientData>
  audioRecordings: AudioAnalysisResult[]
  videoRecordings: VideoAnalysisResult[]
  sensorReadings: SensorData[]
  result?: DiagnosticResult
}
