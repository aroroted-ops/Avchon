import { generateText, Output } from 'ai'
import * as z from 'zod'
import type { DiagnosticSession } from '@/lib/types'

const aiAssessmentSchema = z.object({
  summary: z.string().describe('A comprehensive summary of the diagnostic findings'),
  possibleConditions: z.array(z.object({
    name: z.string().describe('Name of the possible condition'),
    icd10Code: z.string().nullable().describe('ICD-10 code if applicable'),
    probability: z.number().min(0).max(1).describe('Probability score between 0 and 1'),
    supportingFindings: z.array(z.string()).describe('List of findings that support this diagnosis'),
    differentialConsiderations: z.array(z.string()).describe('Other conditions to consider'),
  })).describe('List of possible respiratory conditions'),
  urgencyLevel: z.enum(['routine', 'soon', 'urgent', 'emergency']).describe('How urgently the patient should seek care'),
  recommendations: z.array(z.string()).describe('Recommended actions for the patient'),
  followUpSuggestions: z.array(z.string()).describe('Suggested follow-up care'),
  limitations: z.array(z.string()).describe('Important limitations of this AI assessment'),
  confidence: z.number().min(0).max(1).describe('Overall confidence in the assessment'),
})

export async function POST(req: Request) {
  const { session }: { session: DiagnosticSession } = await req.json()

  // Build the comprehensive prompt with all collected data
  const prompt = buildDiagnosticPrompt(session)

  const { output } = await generateText({
    model: 'anthropic/claude-sonnet-4.6',
    output: Output.object({
      schema: aiAssessmentSchema,
    }),
    system: `You are an AI medical assistant specialized in respiratory health analysis. 
Your role is to analyze patient-provided data including symptoms, audio recordings analysis, video analysis, and vital signs to provide a preliminary assessment.

IMPORTANT DISCLAIMERS:
- You are an AI assistant for educational and informational purposes only
- Your assessment is NOT a medical diagnosis
- Always recommend consulting with a qualified healthcare provider
- Never provide specific treatment recommendations without physician oversight
- Flag any potentially serious conditions for immediate medical attention

When analyzing the data:
1. Consider the patient's reported symptoms and medical history
2. Analyze the audio findings (breath sounds, cough patterns)
3. Evaluate video analysis results (breathing patterns, chest movement)
4. Review vital signs for any abnormalities
5. Cross-reference findings with common respiratory conditions
6. Provide a balanced assessment with appropriate confidence levels`,
    prompt,
  })

  return Response.json({ assessment: output })
}

function buildDiagnosticPrompt(session: DiagnosticSession): string {
  const parts: string[] = []
  
  parts.push('=== PATIENT RESPIRATORY HEALTH ASSESSMENT REQUEST ===\n')
  
  // Patient demographics and history
  if (session.patientData) {
    parts.push('## PATIENT INFORMATION')
    parts.push(`- Age: ${session.patientData.age || 'Not provided'}`)
    parts.push(`- Gender: ${session.patientData.gender || 'Not provided'}`)
    parts.push(`- Smoking status: ${session.patientData.smoker ? `Smoker (${session.patientData.smokingYears || 'unknown'} years)` : 'Non-smoker'}`)
    
    if (session.patientData.medicalHistory?.length) {
      parts.push(`- Medical history: ${session.patientData.medicalHistory.join(', ')}`)
    }
    
    if (session.patientData.currentMedications?.length) {
      parts.push(`- Current medications: ${session.patientData.currentMedications.join(', ')}`)
    }
    parts.push('')
  }
  
  // Symptoms
  if (session.patientData?.symptoms) {
    parts.push('## REPORTED SYMPTOMS')
    const symptoms = session.patientData.symptoms
    
    if (symptoms.cough.present) {
      parts.push(`- Cough: ${symptoms.cough.type || 'present'}, ${symptoms.cough.frequency || ''} frequency, duration: ${symptoms.cough.duration || 'not specified'}${symptoms.cough.worsensAtNight ? ', worsens at night' : ''}`)
    }
    
    if (symptoms.breathingDifficulty.present) {
      parts.push(`- Breathing difficulty: ${symptoms.breathingDifficulty.severity || 'present'}${symptoms.breathingDifficulty.atRest ? ', at rest' : ''}${symptoms.breathingDifficulty.withActivity ? ', with activity' : ''}`)
    }
    
    if (symptoms.chestPain.present) {
      parts.push(`- Chest pain: ${symptoms.chestPain.type || 'present'} at ${symptoms.chestPain.location || 'unspecified location'}${symptoms.chestPain.worsensWithBreathing ? ', worsens with breathing' : ''}`)
    }
    
    if (symptoms.wheezing.present) {
      parts.push(`- Wheezing: ${symptoms.wheezing.timing || 'present'}`)
    }
    
    if (symptoms.fever.present) {
      parts.push(`- Fever: ${symptoms.fever.temperature ? `${symptoms.fever.temperature}°F` : 'present'}, duration: ${symptoms.fever.duration || 'not specified'}`)
    }
    
    if (symptoms.fatigue.present) {
      parts.push(`- Fatigue: ${symptoms.fatigue.severity || 'present'}`)
    }
    
    if (symptoms.otherSymptoms?.length) {
      parts.push(`- Other symptoms: ${symptoms.otherSymptoms.join(', ')}`)
    }
    parts.push('')
  }
  
  // Audio analysis results
  if (session.audioRecordings?.length) {
    parts.push('## AUDIO ANALYSIS RESULTS')
    for (const recording of session.audioRecordings) {
      parts.push(`### ${recording.audioType.charAt(0).toUpperCase() + recording.audioType.slice(1)} Recording`)
      parts.push(`- Duration: ${recording.duration} seconds`)
      parts.push(`- Analysis confidence: ${Math.round(recording.confidence * 100)}%`)
      parts.push('- Findings:')
      for (const finding of recording.findings) {
        parts.push(`  * ${finding.type}${finding.severity ? ` (${finding.severity})` : ''}${finding.location ? ` at ${finding.location}` : ''}: ${finding.description} (${Math.round(finding.confidence * 100)}% confidence)`)
      }
    }
    parts.push('')
  }
  
  // Video analysis results
  if (session.videoRecordings?.length) {
    parts.push('## VIDEO ANALYSIS RESULTS')
    for (const recording of session.videoRecordings) {
      parts.push(`- Duration: ${recording.duration} seconds`)
      parts.push(`- Respiratory rate: ${recording.respiratoryRate} breaths/minute`)
      parts.push(`- Breathing pattern: ${recording.breathingPattern}`)
      parts.push(`- Chest expansion: ${recording.chestExpansion}`)
      parts.push(`- Analysis confidence: ${Math.round(recording.confidence * 100)}%`)
      parts.push('- Visual findings:')
      for (const finding of recording.findings) {
        parts.push(`  * ${finding.type.replace(/_/g, ' ')}${finding.severity ? ` (${finding.severity})` : ''}: ${finding.description} (${Math.round(finding.confidence * 100)}% confidence)`)
      }
    }
    parts.push('')
  }
  
  // Sensor/vital signs data
  if (session.sensorReadings?.length) {
    parts.push('## VITAL SIGNS')
    const latestReading = session.sensorReadings[session.sensorReadings.length - 1]
    
    if (latestReading.pulseOximetry) {
      parts.push(`- Oxygen saturation (SpO2): ${latestReading.pulseOximetry.spo2}%`)
      parts.push(`- Pulse rate: ${latestReading.pulseOximetry.pulseRate} bpm`)
      if (latestReading.pulseOximetry.perfusionIndex) {
        parts.push(`- Perfusion index: ${latestReading.pulseOximetry.perfusionIndex.toFixed(2)}`)
      }
    }
    
    if (latestReading.temperature) {
      parts.push(`- Body temperature: ${latestReading.temperature.value}°${latestReading.temperature.unit === 'fahrenheit' ? 'F' : 'C'}`)
    }
    
    if (latestReading.peakFlowMeter) {
      parts.push(`- Peak flow: ${latestReading.peakFlowMeter.value} L/min${latestReading.peakFlowMeter.percentPredicted ? ` (${latestReading.peakFlowMeter.percentPredicted}% of predicted)` : ''}`)
    }
    parts.push('')
  }
  
  parts.push('=== END OF DATA ===')
  parts.push('')
  parts.push('Please analyze all the provided data and generate a comprehensive respiratory health assessment. Include possible conditions with supporting evidence, urgency level, and recommendations while clearly stating the limitations of this AI-based assessment.')
  
  return parts.join('\n')
}
