'use client'

import { useState, useRef, useEffect, useCallback } from 'react'
import { useDiagnostic } from '@/lib/diagnostic-context'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { Mic, MicOff, Square, Play, Pause, Volume2, VolumeOff, RotateCcw, Check, AlertCircle } from 'lucide-react'
import type { AudioAnalysisResult, AudioFinding } from '@/lib/types'

interface AudioAnalyzerProps {
  onComplete: () => void
}

type RecordingType = 'breathing' | 'cough' | 'speech'

const RECORDING_INSTRUCTIONS: Record<RecordingType, { title: string; instructions: string[]; duration: number }> = {
  breathing: {
    title: 'Normal Breathing Recording',
    instructions: [
      'Find a quiet environment',
      'Hold the device 6-12 inches from your mouth',
      'Breathe normally through your nose and mouth',
      'Record for at least 30 seconds',
    ],
    duration: 30,
  },
  cough: {
    title: 'Cough Recording',
    instructions: [
      'Hold the device near your mouth',
      'Cough naturally 3-5 times',
      'Wait 2-3 seconds between each cough',
      'Try to include both shallow and deep coughs',
    ],
    duration: 20,
  },
  speech: {
    title: 'Speech Recording',
    instructions: [
      'Read the sample text aloud at your normal pace',
      'Speak clearly but naturally',
      'If you experience breathlessness while speaking, that information is valuable',
    ],
    duration: 30,
  },
}

const SAMPLE_TEXT = `The quick brown fox jumps over the lazy dog. 
I can take a deep breath without difficulty. 
Today I am feeling better than yesterday. 
Please count from one to twenty slowly.`

export function AudioAnalyzer({ onComplete }: AudioAnalyzerProps) {
  const { addAudioRecording, isRecording, setIsRecording, isSpeaking, setIsSpeaking } = useDiagnostic()
  const [activeTab, setActiveTab] = useState<RecordingType>('breathing')
  const [recordings, setRecordings] = useState<Record<RecordingType, AudioAnalysisResult | null>>({
    breathing: null,
    cough: null,
    speech: null,
  })
  const [recordingProgress, setRecordingProgress] = useState(0)
  const [isPlaying, setIsPlaying] = useState(false)
  const [waveformData, setWaveformData] = useState<number[]>([])
  const [analyzerState, setAnalyzerState] = useState<'idle' | 'recording' | 'analyzing' | 'complete'>('idle')
  
  const mediaRecorderRef = useRef<MediaRecorder | null>(null)
  const audioContextRef = useRef<AudioContext | null>(null)
  const analyzerRef = useRef<AnalyserNode | null>(null)
  const audioChunksRef = useRef<Blob[]>([])
  const animationFrameRef = useRef<number | null>(null)
  const recordingTimerRef = useRef<NodeJS.Timeout | null>(null)
  const audioElementRef = useRef<HTMLAudioElement | null>(null)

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

  const generateWaveform = useCallback(() => {
    if (!analyzerRef.current) return
    
    const dataArray = new Uint8Array(analyzerRef.current.frequencyBinCount)
    analyzerRef.current.getByteTimeDomainData(dataArray)
    
    // Sample 50 points from the data
    const samples: number[] = []
    const step = Math.floor(dataArray.length / 50)
    for (let i = 0; i < 50; i++) {
      const value = (dataArray[i * step] - 128) / 128
      samples.push(value)
    }
    
    setWaveformData(samples)
    
    if (isRecording) {
      animationFrameRef.current = requestAnimationFrame(generateWaveform)
    }
  }, [isRecording])

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      
      audioContextRef.current = new AudioContext()
      analyzerRef.current = audioContextRef.current.createAnalyser()
      analyzerRef.current.fftSize = 2048
      
      const source = audioContextRef.current.createMediaStreamSource(stream)
      source.connect(analyzerRef.current)
      
      mediaRecorderRef.current = new MediaRecorder(stream)
      audioChunksRef.current = []
      
      mediaRecorderRef.current.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data)
        }
      }
      
      mediaRecorderRef.current.onstop = async () => {
        setAnalyzerState('analyzing')
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' })
        
        // Create audio URL for playback
        const audioUrl = URL.createObjectURL(audioBlob)
        if (audioElementRef.current) {
          audioElementRef.current.src = audioUrl
        }
        
        // Simulate AI analysis (in production, this would call an API)
        await simulateAnalysis(audioBlob)
      }
      
      mediaRecorderRef.current.start()
      setIsRecording(true)
      setAnalyzerState('recording')
      setRecordingProgress(0)
      
      // Start waveform visualization
      animationFrameRef.current = requestAnimationFrame(generateWaveform)
      
      // Progress timer
      const targetDuration = RECORDING_INSTRUCTIONS[activeTab].duration
      const interval = setInterval(() => {
        setRecordingProgress(prev => {
          const newProgress = prev + (100 / targetDuration)
          if (newProgress >= 100) {
            clearInterval(interval)
            stopRecording()
            return 100
          }
          return newProgress
        })
      }, 1000)
      recordingTimerRef.current = interval
      
    } catch (error) {
      console.error('Error accessing microphone:', error)
      setAnalyzerState('idle')
    }
  }

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop()
      mediaRecorderRef.current.stream.getTracks().forEach(track => track.stop())
    }
    
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current)
    }
    
    if (recordingTimerRef.current) {
      clearInterval(recordingTimerRef.current)
    }
    
    setIsRecording(false)
  }

  const simulateAnalysis = async (audioBlob: Blob) => {
    // Simulate processing delay
    await new Promise(resolve => setTimeout(resolve, 2000))
    
    // Generate simulated findings based on recording type
    const findings = generateSimulatedFindings(activeTab)
    
    const result: AudioAnalysisResult = {
      id: crypto.randomUUID(),
      timestamp: new Date(),
      duration: RECORDING_INSTRUCTIONS[activeTab].duration,
      audioType: activeTab,
      waveformData: waveformData.slice(),
      findings,
      confidence: 0.75 + Math.random() * 0.2,
    }
    
    setRecordings(prev => ({ ...prev, [activeTab]: result }))
    addAudioRecording(result)
    setAnalyzerState('complete')
  }

  const generateSimulatedFindings = (type: RecordingType): AudioFinding[] => {
    const findings: AudioFinding[] = []
    
    // Always include a normal finding with varying confidence
    findings.push({
      type: 'normal',
      confidence: 0.6 + Math.random() * 0.3,
      description: 'Normal respiratory sounds detected in majority of recording.',
    })
    
    // Randomly add other findings based on type
    if (type === 'breathing') {
      if (Math.random() > 0.5) {
        findings.push({
          type: 'wheeze',
          location: Math.random() > 0.5 ? 'bilateral' : 'left lower lobe',
          severity: 'mild',
          confidence: 0.65 + Math.random() * 0.25,
          description: 'Mild expiratory wheeze detected during exhalation phase.',
        })
      }
      if (Math.random() > 0.7) {
        findings.push({
          type: 'crackle',
          location: 'right lower lobe',
          severity: 'mild',
          confidence: 0.55 + Math.random() * 0.3,
          description: 'Fine inspiratory crackles noted at end of inspiration.',
        })
      }
    } else if (type === 'cough') {
      findings.push({
        type: 'cough_pattern',
        severity: Math.random() > 0.5 ? 'mild' : 'moderate',
        confidence: 0.7 + Math.random() * 0.2,
        description: Math.random() > 0.5 
          ? 'Dry, non-productive cough pattern identified.'
          : 'Productive cough with possible mucus congestion.',
      })
    }
    
    return findings
  }

  const resetRecording = () => {
    setRecordings(prev => ({ ...prev, [activeTab]: null }))
    setAnalyzerState('idle')
    setRecordingProgress(0)
    setWaveformData([])
  }

  const togglePlayback = () => {
    if (audioElementRef.current) {
      if (isPlaying) {
        audioElementRef.current.pause()
      } else {
        audioElementRef.current.play()
      }
      setIsPlaying(!isPlaying)
    }
  }

  const canProceed = Object.values(recordings).some(r => r !== null)

  useEffect(() => {
    return () => {
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current)
      }
      if (recordingTimerRef.current) {
        clearInterval(recordingTimerRef.current)
      }
    }
  }, [])

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Mic className="h-5 w-5 text-primary" />
          Audio Analysis
        </CardTitle>
        <CardDescription>
          Record your breathing sounds, cough, and speech for AI analysis
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Tabs value={activeTab} onValueChange={(v) => setActiveTab(v as RecordingType)}>
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="breathing" className="flex items-center gap-2">
              Breathing
              {recordings.breathing && <Check className="h-3 w-3 text-green-500" />}
            </TabsTrigger>
            <TabsTrigger value="cough" className="flex items-center gap-2">
              Cough
              {recordings.cough && <Check className="h-3 w-3 text-green-500" />}
            </TabsTrigger>
            <TabsTrigger value="speech" className="flex items-center gap-2">
              Speech
              {recordings.speech && <Check className="h-3 w-3 text-green-500" />}
            </TabsTrigger>
          </TabsList>

          {(['breathing', 'cough', 'speech'] as RecordingType[]).map((type) => (
            <TabsContent key={type} value={type} className="space-y-6">
              {/* Instructions */}
              <div className="rounded-lg bg-muted/50 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="font-medium">{RECORDING_INSTRUCTIONS[type].title}</h4>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => isSpeaking ? stopSpeaking() : speakText(RECORDING_INSTRUCTIONS[type].instructions.join('. '))}
                    aria-label={isSpeaking ? 'Stop speaking' : 'Read instructions'}
                  >
                    {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
                  </Button>
                </div>
                <ul className="space-y-1.5 text-sm text-muted-foreground">
                  {RECORDING_INSTRUCTIONS[type].instructions.map((instruction, i) => (
                    <li key={i} className="flex items-start gap-2">
                      <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-primary/10 text-xs text-primary">
                        {i + 1}
                      </span>
                      {instruction}
                    </li>
                  ))}
                </ul>
                {type === 'speech' && (
                  <div className="mt-3 rounded border border-border bg-background p-3">
                    <p className="text-sm font-medium mb-1">Read this text aloud:</p>
                    <p className="text-sm text-muted-foreground italic">{SAMPLE_TEXT}</p>
                  </div>
                )}
              </div>

              {/* Waveform Visualization */}
              <div className="relative h-32 rounded-lg border border-border bg-secondary/30 overflow-hidden">
                {analyzerState === 'idle' && !recordings[type] && (
                  <div className="absolute inset-0 flex items-center justify-center text-muted-foreground">
                    <p className="text-sm">Press record to start</p>
                  </div>
                )}
                
                {(analyzerState === 'recording' || recordings[type]) && (
                  <div className="absolute inset-0 flex items-end justify-center gap-0.5 p-4">
                    {(waveformData.length > 0 ? waveformData : recordings[type]?.waveformData || Array(50).fill(0)).map((value, i) => (
                      <div
                        key={i}
                        className="w-1 bg-primary rounded-full transition-all duration-75"
                        style={{
                          height: `${Math.max(10, Math.abs(value) * 100)}%`,
                          opacity: analyzerState === 'recording' ? 1 : 0.6,
                        }}
                      />
                    ))}
                  </div>
                )}
                
                {analyzerState === 'analyzing' && (
                  <div className="absolute inset-0 flex items-center justify-center bg-background/80">
                    <div className="text-center">
                      <div className="animate-spin h-8 w-8 border-2 border-primary border-t-transparent rounded-full mx-auto mb-2" />
                      <p className="text-sm text-muted-foreground">Analyzing audio...</p>
                    </div>
                  </div>
                )}
              </div>

              {/* Recording Controls */}
              <div className="flex items-center justify-center gap-4">
                {analyzerState === 'idle' && !recordings[type] && (
                  <Button
                    size="lg"
                    onClick={startRecording}
                    className="h-14 w-14 rounded-full"
                  >
                    <Mic className="h-6 w-6" />
                    <span className="sr-only">Start recording</span>
                  </Button>
                )}
                
                {analyzerState === 'recording' && (
                  <>
                    <Button
                      size="lg"
                      variant="destructive"
                      onClick={stopRecording}
                      className="h-14 w-14 rounded-full animate-pulse"
                    >
                      <Square className="h-6 w-6" />
                      <span className="sr-only">Stop recording</span>
                    </Button>
                    <div className="flex flex-col items-center gap-1 min-w-32">
                      <Progress value={recordingProgress} className="h-2" />
                      <p className="text-xs text-muted-foreground">
                        {Math.round(recordingProgress * RECORDING_INSTRUCTIONS[type].duration / 100)}s / {RECORDING_INSTRUCTIONS[type].duration}s
                      </p>
                    </div>
                  </>
                )}
                
                {(analyzerState === 'complete' || recordings[type]) && (
                  <>
                    <Button
                      size="lg"
                      variant="outline"
                      onClick={togglePlayback}
                      className="h-14 w-14 rounded-full"
                    >
                      {isPlaying ? <Pause className="h-6 w-6" /> : <Play className="h-6 w-6" />}
                      <span className="sr-only">{isPlaying ? 'Pause' : 'Play'}</span>
                    </Button>
                    <Button
                      size="lg"
                      variant="ghost"
                      onClick={resetRecording}
                      className="h-14 w-14 rounded-full"
                    >
                      <RotateCcw className="h-6 w-6" />
                      <span className="sr-only">Re-record</span>
                    </Button>
                  </>
                )}
              </div>

              {/* Analysis Results */}
              {recordings[type] && (
                <div className="space-y-4">
                  <h4 className="font-medium flex items-center gap-2">
                    Analysis Results
                    <Badge variant="secondary">
                      {Math.round(recordings[type]!.confidence * 100)}% confidence
                    </Badge>
                  </h4>
                  <div className="space-y-2">
                    {recordings[type]!.findings.map((finding, i) => (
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
                              {finding.type.replace('_', ' ')}
                            </span>
                            {finding.location && (
                              <Badge variant="outline" className="text-xs">
                                {finding.location}
                              </Badge>
                            )}
                            {finding.severity && (
                              <Badge
                                variant={finding.severity === 'severe' ? 'destructive' : 'secondary'}
                                className="text-xs"
                              >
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
            </TabsContent>
          ))}
        </Tabs>

        {/* Hidden audio element for playback */}
        <audio ref={audioElementRef} onEnded={() => setIsPlaying(false)} className="hidden" />

        <div className="mt-8 flex justify-end">
          <Button onClick={onComplete} disabled={!canProceed}>
            Continue to Video Analysis
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
