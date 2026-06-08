'use client'

import { useState, useEffect, useCallback } from 'react'
import { useDiagnostic } from '@/lib/diagnostic-context'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Separator } from '@/components/ui/separator'
import { Accordion, AccordionContent, AccordionItem, AccordionTrigger } from '@/components/ui/accordion'
import { 
  AlertTriangle, 
  AlertCircle, 
  CheckCircle, 
  Clock, 
  FileText, 
  Printer,
  Download,
  RotateCcw,
  Volume2,
  VolumeOff,
  Stethoscope,
  Activity,
  ShieldAlert,
  Phone
} from 'lucide-react'
import type { AIAssessment, PossibleCondition } from '@/lib/types'

interface ResultsDashboardProps {
  onRestart: () => void
}

export function ResultsDashboard({ onRestart }: ResultsDashboardProps) {
  const { session, isSpeaking, setIsSpeaking } = useDiagnostic()
  const [assessment, setAssessment] = useState<AIAssessment | null>(null)
  const [isLoading, setIsLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [analysisStep, setAnalysisStep] = useState(0)

  const analysisSteps = [
    'Processing patient questionnaire...',
    'Analyzing audio recordings...',
    'Evaluating video data...',
    'Processing vital signs...',
    'Running AI diagnostic model...',
    'Generating assessment report...',
  ]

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

  useEffect(() => {
    const runDiagnosis = async () => {
      if (!session) return
      
      setIsLoading(true)
      setError(null)
      
      // Simulate step-by-step analysis progress
      for (let i = 0; i < analysisSteps.length - 1; i++) {
        setAnalysisStep(i)
        await new Promise(resolve => setTimeout(resolve, 800))
      }
      setAnalysisStep(analysisSteps.length - 1)
      
      try {
        const response = await fetch('/api/diagnose', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session }),
        })
        
        if (!response.ok) {
          throw new Error('Failed to generate diagnosis')
        }
        
        const data = await response.json()
        setAssessment(data.assessment)
      } catch (err) {
        console.error('Diagnosis error:', err)
        setError('Unable to generate AI assessment. Please try again.')
      } finally {
        setIsLoading(false)
      }
    }
    
    runDiagnosis()
  }, [session])

  const getUrgencyColor = (level: string) => {
    switch (level) {
      case 'emergency':
        return 'bg-red-500 text-white'
      case 'urgent':
        return 'bg-orange-500 text-white'
      case 'soon':
        return 'bg-yellow-500 text-black'
      case 'routine':
        return 'bg-green-500 text-white'
      default:
        return 'bg-muted text-muted-foreground'
    }
  }

  const getUrgencyIcon = (level: string) => {
    switch (level) {
      case 'emergency':
        return <Phone className="h-5 w-5" />
      case 'urgent':
        return <AlertTriangle className="h-5 w-5" />
      case 'soon':
        return <Clock className="h-5 w-5" />
      case 'routine':
        return <CheckCircle className="h-5 w-5" />
      default:
        return <Activity className="h-5 w-5" />
    }
  }

  const handlePrint = () => {
    window.print()
  }

  const handleDownload = () => {
    if (!assessment) return
    
    const report = generateTextReport(assessment)
    const blob = new Blob([report], { type: 'text/plain' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `respiratory-assessment-${new Date().toISOString().split('T')[0]}.txt`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  const generateTextReport = (assessment: AIAssessment): string => {
    const lines = [
      '=== RESPIRATORY HEALTH ASSESSMENT REPORT ===',
      `Generated: ${new Date().toLocaleString()}`,
      '',
      '--- SUMMARY ---',
      assessment.summary,
      '',
      '--- URGENCY LEVEL ---',
      `${assessment.urgencyLevel.toUpperCase()} - ${getUrgencyDescription(assessment.urgencyLevel)}`,
      '',
      '--- POSSIBLE CONDITIONS ---',
    ]
    
    assessment.possibleConditions.forEach((condition, i) => {
      lines.push(`${i + 1}. ${condition.name} (${Math.round(condition.probability * 100)}% probability)`)
      if (condition.icd10Code) {
        lines.push(`   ICD-10: ${condition.icd10Code}`)
      }
      lines.push('   Supporting findings:')
      condition.supportingFindings.forEach(f => lines.push(`   - ${f}`))
    })
    
    lines.push('')
    lines.push('--- RECOMMENDATIONS ---')
    assessment.recommendations.forEach(r => lines.push(`- ${r}`))
    
    lines.push('')
    lines.push('--- FOLLOW-UP SUGGESTIONS ---')
    assessment.followUpSuggestions.forEach(s => lines.push(`- ${s}`))
    
    lines.push('')
    lines.push('--- IMPORTANT LIMITATIONS ---')
    assessment.limitations.forEach(l => lines.push(`- ${l}`))
    
    lines.push('')
    lines.push('=== END OF REPORT ===')
    lines.push('')
    lines.push('DISCLAIMER: This assessment is generated by AI and is for informational purposes only.')
    lines.push('It is not a medical diagnosis. Please consult a qualified healthcare provider.')
    
    return lines.join('\n')
  }

  const getUrgencyDescription = (level: string): string => {
    switch (level) {
      case 'emergency':
        return 'Seek immediate medical attention or call emergency services'
      case 'urgent':
        return 'See a healthcare provider within 24-48 hours'
      case 'soon':
        return 'Schedule an appointment within the next few days'
      case 'routine':
        return 'Follow up at your next regular appointment'
      default:
        return ''
    }
  }

  if (isLoading) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Stethoscope className="h-5 w-5 text-primary" />
            Generating AI Assessment
          </CardTitle>
          <CardDescription>
            Analyzing your respiratory health data...
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-6">
          <div className="space-y-4">
            {analysisSteps.map((step, i) => (
              <div key={i} className="flex items-center gap-3">
                {i < analysisStep ? (
                  <CheckCircle className="h-5 w-5 text-green-500" />
                ) : i === analysisStep ? (
                  <div className="h-5 w-5 rounded-full border-2 border-primary border-t-transparent animate-spin" />
                ) : (
                  <div className="h-5 w-5 rounded-full border-2 border-muted" />
                )}
                <span className={i <= analysisStep ? 'text-foreground' : 'text-muted-foreground'}>
                  {step}
                </span>
              </div>
            ))}
          </div>
          <Progress value={(analysisStep / (analysisSteps.length - 1)) * 100} className="h-2" />
        </CardContent>
      </Card>
    )
  }

  if (error) {
    return (
      <Card className="w-full">
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-destructive">
            <AlertCircle className="h-5 w-5" />
            Assessment Error
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <Alert variant="destructive">
            <AlertCircle className="h-4 w-4" />
            <AlertTitle>Error</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
          <Button onClick={onRestart} variant="outline">
            <RotateCcw className="mr-2 h-4 w-4" />
            Start New Assessment
          </Button>
        </CardContent>
      </Card>
    )
  }

  if (!assessment) return null

  return (
    <Card className="w-full print:shadow-none">
      <CardHeader>
        <div className="flex items-start justify-between">
          <div>
            <CardTitle className="flex items-center gap-2">
              <Stethoscope className="h-5 w-5 text-primary" />
              AI Respiratory Assessment
            </CardTitle>
            <CardDescription>
              Generated on {new Date().toLocaleDateString()} at {new Date().toLocaleTimeString()}
            </CardDescription>
          </div>
          <div className="flex gap-2 print:hidden">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => isSpeaking ? stopSpeaking() : speakText(assessment.summary)}
              aria-label={isSpeaking ? 'Stop speaking' : 'Read summary'}
            >
              {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
            </Button>
            <Button variant="ghost" size="sm" onClick={handlePrint}>
              <Printer className="h-4 w-4" />
            </Button>
            <Button variant="ghost" size="sm" onClick={handleDownload}>
              <Download className="h-4 w-4" />
            </Button>
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Urgency Alert */}
        {assessment.urgencyLevel === 'emergency' && (
          <Alert variant="destructive" className="border-red-500 bg-red-50 dark:bg-red-950">
            <Phone className="h-4 w-4" />
            <AlertTitle>Emergency - Immediate Action Required</AlertTitle>
            <AlertDescription>
              Based on your symptoms, we recommend seeking immediate medical attention. 
              Call emergency services (911) or go to the nearest emergency room.
            </AlertDescription>
          </Alert>
        )}

        {assessment.urgencyLevel === 'urgent' && (
          <Alert className="border-orange-500 bg-orange-50 dark:bg-orange-950">
            <AlertTriangle className="h-4 w-4 text-orange-600" />
            <AlertTitle className="text-orange-800 dark:text-orange-200">Urgent Care Recommended</AlertTitle>
            <AlertDescription className="text-orange-700 dark:text-orange-300">
              Your symptoms suggest you should see a healthcare provider within the next 24-48 hours.
            </AlertDescription>
          </Alert>
        )}

        {/* Urgency Badge */}
        <div className="flex items-center gap-3">
          <span className="text-sm font-medium text-muted-foreground">Care Urgency:</span>
          <Badge className={`${getUrgencyColor(assessment.urgencyLevel)} flex items-center gap-1.5`}>
            {getUrgencyIcon(assessment.urgencyLevel)}
            <span className="capitalize">{assessment.urgencyLevel}</span>
          </Badge>
          <Badge variant="outline">
            {Math.round(assessment.confidence * 100)}% confidence
          </Badge>
        </div>

        {/* Summary */}
        <div className="space-y-2">
          <h3 className="font-semibold flex items-center gap-2">
            <FileText className="h-4 w-4" />
            Assessment Summary
          </h3>
          <p className="text-muted-foreground leading-relaxed">
            {assessment.summary}
          </p>
        </div>

        <Separator />

        {/* Possible Conditions */}
        <div className="space-y-4">
          <h3 className="font-semibold flex items-center gap-2">
            <Activity className="h-4 w-4" />
            Possible Conditions
          </h3>
          <div className="space-y-3">
            {assessment.possibleConditions.map((condition, i) => (
              <ConditionCard key={i} condition={condition} rank={i + 1} />
            ))}
          </div>
        </div>

        <Separator />

        {/* Recommendations */}
        <div className="space-y-3">
          <h3 className="font-semibold flex items-center gap-2">
            <CheckCircle className="h-4 w-4 text-green-500" />
            Recommendations
          </h3>
          <ul className="space-y-2">
            {assessment.recommendations.map((rec, i) => (
              <li key={i} className="flex items-start gap-2">
                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-green-100 text-green-700 text-xs dark:bg-green-900 dark:text-green-300">
                  {i + 1}
                </span>
                <span className="text-muted-foreground">{rec}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Follow-up Suggestions */}
        <div className="space-y-3">
          <h3 className="font-semibold flex items-center gap-2">
            <Clock className="h-4 w-4 text-blue-500" />
            Follow-up Suggestions
          </h3>
          <ul className="space-y-2">
            {assessment.followUpSuggestions.map((suggestion, i) => (
              <li key={i} className="flex items-start gap-2 text-muted-foreground">
                <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-blue-500 shrink-0" />
                {suggestion}
              </li>
            ))}
          </ul>
        </div>

        <Separator />

        {/* Limitations Disclaimer */}
        <Alert className="bg-muted/50">
          <ShieldAlert className="h-4 w-4" />
          <AlertTitle>Important Limitations</AlertTitle>
          <AlertDescription>
            <ul className="mt-2 space-y-1 text-sm">
              {assessment.limitations.map((limitation, i) => (
                <li key={i} className="flex items-start gap-2">
                  <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-muted-foreground shrink-0" />
                  {limitation}
                </li>
              ))}
            </ul>
          </AlertDescription>
        </Alert>

        {/* Standard Medical Disclaimer */}
        <div className="rounded-lg border border-border bg-secondary/30 p-4 text-sm text-muted-foreground">
          <p className="font-medium text-foreground mb-2">Medical Disclaimer</p>
          <p>
            This AI-generated assessment is for informational and educational purposes only and does not constitute 
            medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified 
            health provider with any questions you may have regarding a medical condition. Never disregard 
            professional medical advice or delay in seeking it because of information provided by this tool.
          </p>
        </div>

        {/* Actions */}
        <div className="flex flex-wrap gap-3 pt-4 print:hidden">
          <Button onClick={onRestart} variant="outline">
            <RotateCcw className="mr-2 h-4 w-4" />
            Start New Assessment
          </Button>
          <Button variant="secondary" onClick={handleDownload}>
            <Download className="mr-2 h-4 w-4" />
            Download Report
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}

function ConditionCard({ condition, rank }: { condition: PossibleCondition; rank: number }) {
  const probabilityPercent = Math.round(condition.probability * 100)
  
  const getProbabilityColor = (prob: number) => {
    if (prob >= 70) return 'bg-red-500'
    if (prob >= 40) return 'bg-yellow-500'
    return 'bg-green-500'
  }

  return (
    <div className="rounded-lg border border-border p-4">
      <div className="flex items-start justify-between gap-4">
        <div className="flex items-start gap-3">
          <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary font-semibold text-sm">
            {rank}
          </span>
          <div>
            <h4 className="font-medium">{condition.name}</h4>
            {condition.icd10Code && (
              <p className="text-xs text-muted-foreground">ICD-10: {condition.icd10Code}</p>
            )}
          </div>
        </div>
        <div className="text-right">
          <span className="text-lg font-bold">{probabilityPercent}%</span>
          <p className="text-xs text-muted-foreground">probability</p>
        </div>
      </div>
      
      <div className="mt-3">
        <Progress value={probabilityPercent} className={`h-2 ${getProbabilityColor(probabilityPercent)}`} />
      </div>
      
      <Accordion type="single" collapsible className="mt-3">
        <AccordionItem value="details" className="border-none">
          <AccordionTrigger className="py-2 text-sm hover:no-underline">
            View supporting details
          </AccordionTrigger>
          <AccordionContent>
            <div className="space-y-3 pt-2">
              <div>
                <p className="text-xs font-medium text-muted-foreground mb-1">Supporting Findings:</p>
                <ul className="space-y-1">
                  {condition.supportingFindings.map((finding, i) => (
                    <li key={i} className="flex items-start gap-2 text-sm">
                      <CheckCircle className="h-4 w-4 text-green-500 shrink-0 mt-0.5" />
                      {finding}
                    </li>
                  ))}
                </ul>
              </div>
              {condition.differentialConsiderations.length > 0 && (
                <div>
                  <p className="text-xs font-medium text-muted-foreground mb-1">Differential Considerations:</p>
                  <ul className="space-y-1">
                    {condition.differentialConsiderations.map((consideration, i) => (
                      <li key={i} className="flex items-start gap-2 text-sm text-muted-foreground">
                        <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
                        {consideration}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </AccordionContent>
        </AccordionItem>
      </Accordion>
    </div>
  )
}
