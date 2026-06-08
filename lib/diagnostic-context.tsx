'use client'

import { createContext, useContext, useState, useCallback, type ReactNode } from 'react'
import type { 
  DiagnosticSession, 
  PatientData, 
  AudioAnalysisResult, 
  VideoAnalysisResult, 
  SensorData,
  DiagnosticResult 
} from './types'

interface DiagnosticContextType {
  session: DiagnosticSession | null
  startSession: () => void
  updatePatientData: (data: Partial<PatientData>) => void
  addAudioRecording: (recording: AudioAnalysisResult) => void
  addVideoRecording: (recording: VideoAnalysisResult) => void
  addSensorReading: (reading: SensorData) => void
  setSessionStatus: (status: DiagnosticSession['status']) => void
  setResult: (result: DiagnosticResult) => void
  resetSession: () => void
  isRecording: boolean
  setIsRecording: (recording: boolean) => void
  isSpeaking: boolean
  setIsSpeaking: (speaking: boolean) => void
}

const DiagnosticContext = createContext<DiagnosticContextType | null>(null)

export function DiagnosticProvider({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<DiagnosticSession | null>(null)
  const [isRecording, setIsRecording] = useState(false)
  const [isSpeaking, setIsSpeaking] = useState(false)

  const startSession = useCallback(() => {
    setSession({
      id: crypto.randomUUID(),
      startTime: new Date(),
      status: 'questionnaire',
      audioRecordings: [],
      videoRecordings: [],
      sensorReadings: [],
    })
  }, [])

  const updatePatientData = useCallback((data: Partial<PatientData>) => {
    setSession(prev => {
      if (!prev) return prev
      return {
        ...prev,
        patientData: {
          ...prev.patientData,
          ...data,
        } as Partial<PatientData>,
      }
    })
  }, [])

  const addAudioRecording = useCallback((recording: AudioAnalysisResult) => {
    setSession(prev => {
      if (!prev) return prev
      return {
        ...prev,
        audioRecordings: [...prev.audioRecordings, recording],
      }
    })
  }, [])

  const addVideoRecording = useCallback((recording: VideoAnalysisResult) => {
    setSession(prev => {
      if (!prev) return prev
      return {
        ...prev,
        videoRecordings: [...prev.videoRecordings, recording],
      }
    })
  }, [])

  const addSensorReading = useCallback((reading: SensorData) => {
    setSession(prev => {
      if (!prev) return prev
      return {
        ...prev,
        sensorReadings: [...prev.sensorReadings, reading],
      }
    })
  }, [])

  const setSessionStatus = useCallback((status: DiagnosticSession['status']) => {
    setSession(prev => {
      if (!prev) return prev
      return { ...prev, status }
    })
  }, [])

  const setResult = useCallback((result: DiagnosticResult) => {
    setSession(prev => {
      if (!prev) return prev
      return { ...prev, result, status: 'complete' }
    })
  }, [])

  const resetSession = useCallback(() => {
    setSession(null)
    setIsRecording(false)
    setIsSpeaking(false)
  }, [])

  return (
    <DiagnosticContext.Provider
      value={{
        session,
        startSession,
        updatePatientData,
        addAudioRecording,
        addVideoRecording,
        addSensorReading,
        setSessionStatus,
        setResult,
        resetSession,
        isRecording,
        setIsRecording,
        isSpeaking,
        setIsSpeaking,
      }}
    >
      {children}
    </DiagnosticContext.Provider>
  )
}

export function useDiagnostic() {
  const context = useContext(DiagnosticContext)
  if (!context) {
    throw new Error('useDiagnostic must be used within a DiagnosticProvider')
  }
  return context
}
