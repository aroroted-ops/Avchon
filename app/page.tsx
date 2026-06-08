'use client'

import { useState } from 'react'
import { DiagnosticProvider, useDiagnostic } from '@/lib/diagnostic-context'
import { PatientQuestionnaire } from '@/components/patient-questionnaire'
import { AudioAnalyzer } from '@/components/audio-analyzer'
import { VideoAnalyzer } from '@/components/video-analyzer'
import { SensorInput } from '@/components/sensor-input'
import { ResultsDashboard } from '@/components/results-dashboard'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { 
  ClipboardList, 
  Mic, 
  Video, 
  Activity, 
  Stethoscope,
  ChevronLeft,
  AlertCircle,
  Shield
} from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'

type DiagnosticStep = 'welcome' | 'questionnaire' | 'audio' | 'video' | 'sensors' | 'results'

const STEPS: { id: DiagnosticStep; label: string; icon: React.ReactNode }[] = [
  { id: 'questionnaire', label: 'Questionnaire', icon: <ClipboardList className="h-4 w-4" /> },
  { id: 'audio', label: 'Audio', icon: <Mic className="h-4 w-4" /> },
  { id: 'video', label: 'Video', icon: <Video className="h-4 w-4" /> },
  { id: 'sensors', label: 'Sensors', icon: <Activity className="h-4 w-4" /> },
  { id: 'results', label: 'Results', icon: <Stethoscope className="h-4 w-4" /> },
]

function DiagnosticContent() {
  const [currentStep, setCurrentStep] = useState<DiagnosticStep>('welcome')
  const { startSession, resetSession } = useDiagnostic()

  const handleStartSession = () => {
    startSession()
    setCurrentStep('questionnaire')
  }

  const handleRestart = () => {
    resetSession()
    setCurrentStep('welcome')
  }

  const getCurrentStepIndex = () => {
    return STEPS.findIndex(s => s.id === currentStep)
  }

  const canGoBack = () => {
    const index = getCurrentStepIndex()
    return index > 0 && currentStep !== 'results'
  }

  const handleBack = () => {
    const index = getCurrentStepIndex()
    if (index > 0) {
      setCurrentStep(STEPS[index - 1].id)
    }
  }

  const progressPercent = () => {
    const index = getCurrentStepIndex()
    if (index < 0) return 0
    return ((index + 1) / STEPS.length) * 100
  }

  if (currentStep === 'welcome') {
    return (
      <div className="flex flex-col items-center justify-center min-h-[calc(100vh-200px)] text-center px-4">
        <div className="max-w-2xl space-y-8">
          {/* Logo/Brand */}
          <div className="space-y-4">
            <div className="mx-auto flex h-20 w-20 items-center justify-center rounded-2xl bg-primary/10">
              <Stethoscope className="h-10 w-10 text-primary" />
            </div>
            <h1 className="text-4xl font-bold tracking-tight text-foreground">
              RespiAI
            </h1>
            <p className="text-xl text-muted-foreground">
              AI-Powered Respiratory Health Assessment
            </p>
          </div>

          {/* Feature highlights */}
          <div className="grid gap-4 sm:grid-cols-2 text-left">
            <div className="rounded-lg border border-border bg-card p-4">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-100 dark:bg-blue-900">
                  <Mic className="h-5 w-5 text-blue-600 dark:text-blue-400" />
                </div>
                <div>
                  <h3 className="font-medium">Audio Analysis</h3>
                  <p className="text-sm text-muted-foreground">Breath & cough patterns</p>
                </div>
              </div>
            </div>
            <div className="rounded-lg border border-border bg-card p-4">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-green-100 dark:bg-green-900">
                  <Video className="h-5 w-5 text-green-600 dark:text-green-400" />
                </div>
                <div>
                  <h3 className="font-medium">Video Analysis</h3>
                  <p className="text-sm text-muted-foreground">Breathing visualization</p>
                </div>
              </div>
            </div>
            <div className="rounded-lg border border-border bg-card p-4">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-orange-100 dark:bg-orange-900">
                  <Activity className="h-5 w-5 text-orange-600 dark:text-orange-400" />
                </div>
                <div>
                  <h3 className="font-medium">Vital Signs</h3>
                  <p className="text-sm text-muted-foreground">SpO2, pulse, temperature</p>
                </div>
              </div>
            </div>
            <div className="rounded-lg border border-border bg-card p-4">
              <div className="flex items-center gap-3">
                <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-purple-100 dark:bg-purple-900">
                  <Stethoscope className="h-5 w-5 text-purple-600 dark:text-purple-400" />
                </div>
                <div>
                  <h3 className="font-medium">AI Assessment</h3>
                  <p className="text-sm text-muted-foreground">Comprehensive analysis</p>
                </div>
              </div>
            </div>
          </div>

          {/* Important notice */}
          <Alert className="text-left">
            <Shield className="h-4 w-4" />
            <AlertTitle>For Educational & Informational Use</AlertTitle>
            <AlertDescription>
              This tool provides AI-assisted health insights and is not intended to replace 
              professional medical advice, diagnosis, or treatment. Always consult a qualified 
              healthcare provider for medical concerns.
            </AlertDescription>
          </Alert>

          <Button size="lg" onClick={handleStartSession} className="px-8">
            Start Assessment
          </Button>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Progress Header */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          {canGoBack() && (
            <Button variant="ghost" size="sm" onClick={handleBack}>
              <ChevronLeft className="mr-1 h-4 w-4" />
              Back
            </Button>
          )}
          {!canGoBack() && <div />}
          <div className="text-sm text-muted-foreground">
            Step {getCurrentStepIndex() + 1} of {STEPS.length}
          </div>
        </div>

        {/* Step indicators */}
        <div className="flex items-center justify-between">
          {STEPS.map((step, index) => {
            const isActive = step.id === currentStep
            const isComplete = getCurrentStepIndex() > index
            
            return (
              <div key={step.id} className="flex flex-1 items-center">
                <div className="flex flex-col items-center gap-1">
                  <div
                    className={`flex h-10 w-10 items-center justify-center rounded-full border-2 transition-colors ${
                      isActive
                        ? 'border-primary bg-primary text-primary-foreground'
                        : isComplete
                        ? 'border-primary bg-primary/20 text-primary'
                        : 'border-muted-foreground/30 text-muted-foreground'
                    }`}
                  >
                    {step.icon}
                  </div>
                  <span className={`text-xs font-medium hidden sm:block ${isActive ? 'text-primary' : 'text-muted-foreground'}`}>
                    {step.label}
                  </span>
                </div>
                {index < STEPS.length - 1 && (
                  <div className="flex-1 mx-2">
                    <div className={`h-0.5 ${isComplete ? 'bg-primary' : 'bg-muted'}`} />
                  </div>
                )}
              </div>
            )
          })}
        </div>

        <Progress value={progressPercent()} className="h-1.5" />
      </div>

      {/* Step Content */}
      <div>
        {currentStep === 'questionnaire' && (
          <PatientQuestionnaire onComplete={() => setCurrentStep('audio')} />
        )}
        {currentStep === 'audio' && (
          <AudioAnalyzer onComplete={() => setCurrentStep('video')} />
        )}
        {currentStep === 'video' && (
          <VideoAnalyzer onComplete={() => setCurrentStep('sensors')} />
        )}
        {currentStep === 'sensors' && (
          <SensorInput onComplete={() => setCurrentStep('results')} />
        )}
        {currentStep === 'results' && (
          <ResultsDashboard onRestart={handleRestart} />
        )}
      </div>
    </div>
  )
}

export default function DiagnosticPage() {
  return (
    <DiagnosticProvider>
      <div className="min-h-screen bg-background">
        <header className="sticky top-0 z-50 border-b border-border bg-background/95 backdrop-blur supports-[backdrop-filter]:bg-background/60">
          <div className="container mx-auto flex h-16 items-center justify-between px-4">
            <div className="flex items-center gap-3">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary">
                <Stethoscope className="h-5 w-5 text-primary-foreground" />
              </div>
              <span className="text-xl font-semibold">RespiAI</span>
            </div>
            <div className="flex items-center gap-2 text-sm text-muted-foreground">
              <Shield className="h-4 w-4" />
              <span className="hidden sm:inline">For Educational Use Only</span>
            </div>
          </div>
        </header>

        <main className="container mx-auto px-4 py-8 max-w-4xl">
          <DiagnosticContent />
        </main>

        <footer className="border-t border-border py-6 mt-auto">
          <div className="container mx-auto px-4 text-center text-sm text-muted-foreground">
            <p className="flex items-center justify-center gap-2">
              <AlertCircle className="h-4 w-4" />
              This tool is for educational purposes only and does not provide medical diagnosis.
            </p>
            <p className="mt-2">
              Always consult a qualified healthcare professional for medical advice.
            </p>
          </div>
        </footer>
      </div>
    </DiagnosticProvider>
  )
}
