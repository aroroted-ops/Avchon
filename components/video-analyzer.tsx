'use client'

import { useState, useRef, useCallback, useEffect } from 'react'
import { useDiagnostic } from '@/lib/diagnostic-context'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { Alert, AlertDescription } from '@/components/ui/alert'
import { Video, VideoOff, Square, Check, AlertCircle, Camera, RotateCcw, Volume2, VolumeOff } from 'lucide-react'
import type { VideoAnalysisResult, VideoFinding } from '@/lib/types'

interface VideoAnalyzerProps {
  onComplete: () => void
}

const VIDEO_INSTRUCTIONS = [
  'Position yourself so your upper body (neck to waist) is visible',
  'Ensure good lighting on your face and chest',
  'Remove any loose clothing that may obstruct view of chest movement',
  'Breathe naturally during the recording',
  'The recording will analyze your breathing pattern and chest movement',
]

export function VideoAnalyzer({ onComplete }: VideoAnalyzerProps) {
  const { addVideoRecording, isRecording, setIsRecording, isSpeaking, setIsSpeaking } = useDiagnostic()
  const [cameraPermission, setCameraPermission] = useState<'prompt' | 'granted' | 'denied'>('prompt')
  const [analyzerState, setAnalyzerState] = useState<'idle' | 'preview' | 'recording' | 'analyzing' | 'complete'>('idle')
  const [recordingProgress, setRecordingProgress] = useState(0)
  const [videoResult, setVideoResult] = useState<VideoAnalysisResult | null>(null)
  const [breathingRate, setBreathingRate] = useState<number>(0)
  
  const videoRef = useRef<HTMLVideoElement>(null)
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const videoChunksRef = useRef<Blob[]>([])
  const streamRef = useRef<MediaStream | null>(null)
  const recordingTimerRef = useRef<NodeJS.Timeout | null>(null)
  const breathingAnimationRef = useRef<NodeJS.Timeout | null>(null)
  
  const RECORDING_DURATION = 30 // seconds

  const speakText = useCallback((text: string) => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel()
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.rate = 0.9
      utterance.onend = () => setIsSpeaking(false)
      setIsSpeaking(true)
      window.speechSynthesis.speak(utterance)
    }
  }, [setIsSpeaking])

  const stopSpeaking = useCallback(() => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel()
      setIsSpeaking(false)
    }
  }, [setIsSpeaking])

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        video: { 
          facingMode: 'user',
          width: { ideal: 1280 },
          height: { ideal: 720 }
        } 
      })
      
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
      }
      
      setCameraPermission('granted')
      setAnalyzerState('preview')
    } catch (error) {
      console.error('Error accessing camera:', error)
      setCameraPermission('denied')
    }
  }

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
  }

  const startRecording = () => {
    if (!streamRef.current) return
    
    videoChunksRef.current = []
    mediaRecorderRef.current = new MediaRecorder(streamRef.current, {
      mimeType: 'video/webm;codecs=vp9'
    })
    
    mediaRecorderRef.current.ondataavailable = (event) => {
      if (event.data.size > 0) {
        videoChunksRef.current.push(event.data)
      }
    }
    
    mediaRecorderRef.current.onstop = async () => {
      setAnalyzerState('analyzing')
      await simulateVideoAnalysis()
    }
    
    mediaRecorderRef.current.start()
    setIsRecording(true)
    setAnalyzerState('recording')
    setRecordingProgress(0)
    
    // Simulate breathing rate detection during recording
    let breathCount = 0
    breathingAnimationRef.current = setInterval(() => {
      breathCount++
      setBreathingRate(12 + Math.floor(Math.random() * 8)) // 12-20 breaths per minute
    }, 3000)
    
    // Progress timer
    const interval = setInterval(() => {
      setRecordingProgress(prev => {
        const newProgress = prev + (100 / RECORDING_DURATION)
        if (newProgress >= 100) {
          clearInterval(interval)
          stopRecording()
          return 100
        }
        return newProgress
      })
    }, 1000)
    recordingTimerRef.current = interval
  }

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop()
    }
    
    if (recordingTimerRef.current) {
      clearInterval(recordingTimerRef.current)
    }
    
    if (breathingAnimationRef.current) {
      clearInterval(breathingAnimationRef.current)
    }
    
    setIsRecording(false)
  }

  const simulateVideoAnalysis = async () => {
    // Simulate processing delay
    await new Promise(resolve => setTimeout(resolve, 3000))
    
    const findings = generateSimulatedFindings()
    const detectedRate = 14 + Math.floor(Math.random() * 6) // 14-20 breaths/min
    
    const result: VideoAnalysisResult = {
      id: crypto.randomUUID(),
      timestamp: new Date(),
      duration: RECORDING_DURATION,
      findings,
      respiratoryRate: detectedRate,
      breathingPattern: detectedRate > 18 ? 'rapid' : detectedRate < 12 ? 'shallow' : 'normal',
      chestExpansion: Math.random() > 0.8 ? 'asymmetric' : 'symmetric',
      confidence: 0.70 + Math.random() * 0.2,
    }
    
    setVideoResult(result)
    addVideoRecording(result)
    setAnalyzerState('complete')
    stopCamera()
  }

  const generateSimulatedFindings = (): VideoFinding[] => {
    const findings: VideoFinding[] = []
    
    findings.push({
      type: 'normal',
      confidence: 0.75 + Math.random() * 0.2,
      description: 'Normal chest wall movement observed during breathing cycle.',
    })
    
    if (Math.random() > 0.6) {
      findings.push({
        type: 'accessory_muscle_use',
        severity: 'mild',
        confidence: 0.55 + Math.random() * 0.3,
        description: 'Slight accessory muscle engagement observed during inspiration.',
      })
    }
    
    if (Math.random() > 0.8) {
      findings.push({
        type: 'pursed_lip_breathing',
        severity: 'mild',
        confidence: 0.60 + Math.random() * 0.25,
        description: 'Pursed lip breathing pattern noted during exhalation.',
      })
    }
    
    return findings
  }

  const resetRecording = () => {
    setVideoResult(null)
    setAnalyzerState('idle')
    setRecordingProgress(0)
    setBreathingRate(0)
    stopCamera()
  }

  useEffect(() => {
    return () => {
      stopCamera()
      if (recordingTimerRef.current) {
        clearInterval(recordingTimerRef.current)
      }
      if (breathingAnimationRef.current) {
        clearInterval(breathingAnimationRef.current)
      }
    }
  }, [])

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Video className="h-5 w-5 text-primary" />
          Video Analysis
        </CardTitle>
        <CardDescription>
          Record video of your breathing for visual pattern analysis
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Instructions */}
        <div className="rounded-lg bg-muted/50 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h4 className="font-medium">Recording Instructions</h4>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => isSpeaking ? stopSpeaking() : speakText(VIDEO_INSTRUCTIONS.join('. '))}
              aria-label={isSpeaking ? 'Stop speaking' : 'Read instructions'}
            >
              {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
            </Button>
          </div>
          <ul className="space-y-1.5 text-sm text-muted-foreground">
            {VIDEO_INSTRUCTIONS.map((instruction, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs text-primary">
                  {i + 1}
                </span>
                {instruction}
              </li>
            ))}
          </ul>
        </div>

        {/* Camera Permission Alert */}
        {cameraPermission === 'denied' && (
          <Alert variant="destructive">
            <AlertCircle className="h-4 w-4" />
            <AlertDescription>
              Camera access was denied. Please enable camera permissions in your browser settings to continue.
            </AlertDescription>
          </Alert>
        )}

        {/* Video Preview / Recording Area */}
        <div className="relative aspect-video rounded-lg overflow-hidden bg-secondary/50 border border-border">
          {analyzerState === 'idle' && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-4">
              <Camera className="h-12 w-12 text-muted-foreground" />
              <p className="text-sm text-muted-foreground">Camera preview will appear here</p>
              <Button onClick={startCamera}>
                <Video className="mr-2 h-4 w-4" />
                Enable Camera
              </Button>
            </div>
          )}
          
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={`w-full h-full object-cover ${analyzerState === 'idle' || analyzerState === 'complete' ? 'hidden' : ''}`}
          />
          
          {/* Recording Overlay */}
          {analyzerState === 'recording' && (
            <div className="absolute inset-0 pointer-events-none">
              {/* Recording indicator */}
              <div className="absolute top-4 left-4 flex items-center gap-2">
                <span className="flex h-3 w-3">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-400 opacity-75" />
                  <span className="relative inline-flex rounded-full h-3 w-3 bg-red-500" />
                </span>
                <span className="text-sm font-medium text-white drop-shadow-lg">Recording</span>
              </div>
              
              {/* Breathing rate overlay */}
              <div className="absolute top-4 right-4 bg-black/50 backdrop-blur-sm rounded-lg px-3 py-2">
                <p className="text-xs text-white/70">Detected Rate</p>
                <p className="text-lg font-bold text-white">{breathingRate} <span className="text-sm font-normal">bpm</span></p>
              </div>
              
              {/* Guide overlay */}
              <div className="absolute inset-4 border-2 border-dashed border-white/30 rounded-lg">
                <div className="absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 text-center">
                  <p className="text-sm text-white/70 drop-shadow-lg">Keep your upper body in frame</p>
                </div>
              </div>
            </div>
          )}
          
          {/* Analyzing Overlay */}
          {analyzerState === 'analyzing' && (
            <div className="absolute inset-0 flex items-center justify-center bg-background/90">
              <div className="text-center">
                <div className="animate-spin h-10 w-10 border-3 border-primary border-t-transparent rounded-full mx-auto mb-3" />
                <p className="text-sm text-muted-foreground">Analyzing video...</p>
                <p className="text-xs text-muted-foreground mt-1">Detecting breathing patterns and chest movement</p>
              </div>
            </div>
          )}
          
          {/* Complete Overlay */}
          {analyzerState === 'complete' && videoResult && (
            <div className="absolute inset-0 flex items-center justify-center bg-secondary/80">
              <div className="text-center">
                <Check className="h-12 w-12 text-green-500 mx-auto mb-3" />
                <p className="font-medium">Analysis Complete</p>
                <p className="text-sm text-muted-foreground mt-1">
                  Respiratory rate: {videoResult.respiratoryRate} breaths/min
                </p>
              </div>
            </div>
          )}
        </div>

        {/* Recording Progress */}
        {analyzerState === 'recording' && (
          <div className="space-y-2">
            <div className="flex items-center justify-between text-sm">
              <span className="text-muted-foreground">Recording progress</span>
              <span>{Math.round(recordingProgress * RECORDING_DURATION / 100)}s / {RECORDING_DURATION}s</span>
            </div>
            <Progress value={recordingProgress} className="h-2" />
          </div>
        )}

        {/* Controls */}
        <div className="flex items-center justify-center gap-4">
          {analyzerState === 'preview' && (
            <Button
              size="lg"
              onClick={startRecording}
              className="h-14 px-6"
            >
              <Video className="mr-2 h-5 w-5" />
              Start Recording
            </Button>
          )}
          
          {analyzerState === 'recording' && (
            <Button
              size="lg"
              variant="destructive"
              onClick={stopRecording}
              className="h-14 px-6 animate-pulse"
            >
              <Square className="mr-2 h-5 w-5" />
              Stop Recording
            </Button>
          )}
          
          {analyzerState === 'complete' && (
            <Button
              size="lg"
              variant="outline"
              onClick={resetRecording}
              className="h-14 px-6"
            >
              <RotateCcw className="mr-2 h-5 w-5" />
              Record Again
            </Button>
          )}
        </div>

        {/* Analysis Results */}
        {videoResult && (
          <div className="space-y-4">
            <h4 className="font-medium flex items-center gap-2">
              Analysis Results
              <Badge variant="secondary">
                {Math.round(videoResult.confidence * 100)}% confidence
              </Badge>
            </h4>
            
            {/* Key Metrics */}
            <div className="grid grid-cols-3 gap-4">
              <div className="rounded-lg border border-border p-3 text-center">
                <p className="text-2xl font-bold text-primary">{videoResult.respiratoryRate}</p>
                <p className="text-xs text-muted-foreground">Breaths/min</p>
              </div>
              <div className="rounded-lg border border-border p-3 text-center">
                <p className="text-lg font-semibold capitalize">{videoResult.breathingPattern}</p>
                <p className="text-xs text-muted-foreground">Pattern</p>
              </div>
              <div className="rounded-lg border border-border p-3 text-center">
                <p className="text-lg font-semibold capitalize">{videoResult.chestExpansion}</p>
                <p className="text-xs text-muted-foreground">Chest Expansion</p>
              </div>
            </div>
            
            {/* Findings */}
            <div className="space-y-2">
              {videoResult.findings.map((finding, i) => (
                <div
                  key={i}
                  className={`rounded-lg border p-3 ${
                    finding.type === 'normal'
                      ? 'border-green-200 bg-green-50 dark:border-green-900 dark:bg-green-950'
                      : 'border-yellow-200 bg-yellow-50 dark:border-yellow-900 dark:bg-yellow-950'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      {finding.type === 'normal' ? (
                        <Check className="h-4 w-4 text-green-600 dark:text-green-400" />
                      ) : (
                        <AlertCircle className="h-4 w-4 text-yellow-600 dark:text-yellow-400" />
                      )}
                      <span className="font-medium capitalize">
                        {finding.type.replace(/_/g, ' ')}
                      </span>
                      {finding.severity && (
                        <Badge variant="secondary" className="text-xs">
                          {finding.severity}
                        </Badge>
                      )}
                    </div>
                    <span className="text-xs text-muted-foreground">
                      {Math.round(finding.confidence * 100)}%
                    </span>
                  </div>
                  <p className="mt-1 text-sm text-muted-foreground">
                    {finding.description}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}

        <div className="mt-8 flex justify-end">
          <Button onClick={onComplete} disabled={!videoResult}>
            Continue to Sensor Input
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
