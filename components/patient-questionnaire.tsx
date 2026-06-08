'use client'

import { useState } from 'react'
import { useDiagnostic } from '@/lib/diagnostic-context'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { RadioGroup, RadioGroupItem } from '@/components/ui/radio-group'
import { Checkbox } from '@/components/ui/checkbox'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import { Progress } from '@/components/ui/progress'
import { ChevronRight, ChevronLeft, Mic, Volume2, VolumeOff } from 'lucide-react'
import type { PatientData, SymptomData } from '@/lib/types'

interface QuestionnaireProps {
  onComplete: () => void
}

const MEDICAL_CONDITIONS = [
  'Asthma',
  'COPD',
  'Bronchitis (chronic)',
  'Pneumonia (previous)',
  'Tuberculosis (previous)',
  'Lung cancer',
  'Heart disease',
  'Diabetes',
  'Hypertension',
  'Allergies',
  'Sleep apnea',
  'COVID-19 (previous)',
]

export function PatientQuestionnaire({ onComplete }: QuestionnaireProps) {
  const { updatePatientData, isSpeaking, setIsSpeaking } = useDiagnostic()
  const [step, setStep] = useState(1)
  const totalSteps = 4
  
  const [formData, setFormData] = useState({
    age: '',
    gender: '' as 'male' | 'female' | 'other' | '',
    smoker: false,
    smokingYears: '',
    medicalHistory: [] as string[],
    currentMedications: '',
    symptoms: {
      cough: { present: false, type: '', duration: '', frequency: '', worsensAtNight: false },
      breathingDifficulty: { present: false, severity: '', atRest: false, withActivity: false },
      chestPain: { present: false, location: '', type: '', worsensWithBreathing: false },
      wheezing: { present: false, timing: '' },
      fever: { present: false, temperature: '', duration: '' },
      fatigue: { present: false, severity: '' },
      otherSymptoms: '',
    },
  })

  const speakText = (text: string) => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel()
      const utterance = new SpeechSynthesisUtterance(text)
      utterance.rate = 0.9
      utterance.onend = () => setIsSpeaking(false)
      setIsSpeaking(true)
      window.speechSynthesis.speak(utterance)
    }
  }

  const stopSpeaking = () => {
    if ('speechSynthesis' in window) {
      window.speechSynthesis.cancel()
      setIsSpeaking(false)
    }
  }

  const handleNext = () => {
    if (step < totalSteps) {
      setStep(step + 1)
    } else {
      // Submit questionnaire
      const patientData: Partial<PatientData> = {
        id: crypto.randomUUID(),
        age: parseInt(formData.age) || 0,
        gender: formData.gender as 'male' | 'female' | 'other',
        smoker: formData.smoker,
        smokingYears: formData.smokingYears ? parseInt(formData.smokingYears) : undefined,
        medicalHistory: formData.medicalHistory,
        currentMedications: formData.currentMedications.split(',').map(m => m.trim()).filter(Boolean),
        symptoms: {
          cough: {
            present: formData.symptoms.cough.present,
            type: formData.symptoms.cough.type as SymptomData['cough']['type'],
            duration: formData.symptoms.cough.duration || undefined,
            frequency: formData.symptoms.cough.frequency as SymptomData['cough']['frequency'],
            worsensAtNight: formData.symptoms.cough.worsensAtNight,
          },
          breathingDifficulty: {
            present: formData.symptoms.breathingDifficulty.present,
            severity: formData.symptoms.breathingDifficulty.severity as SymptomData['breathingDifficulty']['severity'],
            atRest: formData.symptoms.breathingDifficulty.atRest,
            withActivity: formData.symptoms.breathingDifficulty.withActivity,
          },
          chestPain: {
            present: formData.symptoms.chestPain.present,
            location: formData.symptoms.chestPain.location || undefined,
            type: formData.symptoms.chestPain.type as SymptomData['chestPain']['type'],
            worsensWithBreathing: formData.symptoms.chestPain.worsensWithBreathing,
          },
          wheezing: {
            present: formData.symptoms.wheezing.present,
            timing: formData.symptoms.wheezing.timing as SymptomData['wheezing']['timing'],
          },
          fever: {
            present: formData.symptoms.fever.present,
            temperature: formData.symptoms.fever.temperature ? parseFloat(formData.symptoms.fever.temperature) : undefined,
            duration: formData.symptoms.fever.duration || undefined,
          },
          fatigue: {
            present: formData.symptoms.fatigue.present,
            severity: formData.symptoms.fatigue.severity as SymptomData['fatigue']['severity'],
          },
          otherSymptoms: formData.symptoms.otherSymptoms.split(',').map(s => s.trim()).filter(Boolean),
        },
        vitalSigns: {},
      }
      updatePatientData(patientData)
      onComplete()
    }
  }

  const renderStep = () => {
    switch (step) {
      case 1:
        return (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold text-foreground">Basic Information</h3>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => isSpeaking ? stopSpeaking() : speakText('Please provide your basic information including your age and gender.')}
                aria-label={isSpeaking ? 'Stop speaking' : 'Read aloud'}
              >
                {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              </Button>
            </div>
            
            <div className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="age">Age</Label>
                <Input
                  id="age"
                  type="number"
                  placeholder="Enter your age"
                  value={formData.age}
                  onChange={(e) => setFormData({ ...formData, age: e.target.value })}
                  min={0}
                  max={120}
                />
              </div>
              
              <div className="space-y-2">
                <Label>Gender</Label>
                <RadioGroup
                  value={formData.gender}
                  onValueChange={(value) => setFormData({ ...formData, gender: value as typeof formData.gender })}
                  className="flex gap-4"
                >
                  <div className="flex items-center space-x-2">
                    <RadioGroupItem value="male" id="male" />
                    <Label htmlFor="male" className="cursor-pointer">Male</Label>
                  </div>
                  <div className="flex items-center space-x-2">
                    <RadioGroupItem value="female" id="female" />
                    <Label htmlFor="female" className="cursor-pointer">Female</Label>
                  </div>
                  <div className="flex items-center space-x-2">
                    <RadioGroupItem value="other" id="other" />
                    <Label htmlFor="other" className="cursor-pointer">Other</Label>
                  </div>
                </RadioGroup>
              </div>
            </div>

            <div className="space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="smoker"
                  checked={formData.smoker}
                  onCheckedChange={(checked) => setFormData({ ...formData, smoker: checked === true })}
                />
                <Label htmlFor="smoker" className="cursor-pointer">Current or former smoker</Label>
              </div>
              
              {formData.smoker && (
                <div className="ml-6 space-y-2">
                  <Label htmlFor="smokingYears">Years of smoking</Label>
                  <Input
                    id="smokingYears"
                    type="number"
                    placeholder="Number of years"
                    value={formData.smokingYears}
                    onChange={(e) => setFormData({ ...formData, smokingYears: e.target.value })}
                    className="w-32"
                    min={0}
                  />
                </div>
              )}
            </div>
          </div>
        )

      case 2:
        return (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold text-foreground">Medical History</h3>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => isSpeaking ? stopSpeaking() : speakText('Select any medical conditions that apply to you from the list below.')}
                aria-label={isSpeaking ? 'Stop speaking' : 'Read aloud'}
              >
                {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              </Button>
            </div>
            
            <div className="grid gap-3 sm:grid-cols-2">
              {MEDICAL_CONDITIONS.map((condition) => (
                <div key={condition} className="flex items-center space-x-2">
                  <Checkbox
                    id={condition}
                    checked={formData.medicalHistory.includes(condition)}
                    onCheckedChange={(checked) => {
                      if (checked) {
                        setFormData({ ...formData, medicalHistory: [...formData.medicalHistory, condition] })
                      } else {
                        setFormData({ ...formData, medicalHistory: formData.medicalHistory.filter(c => c !== condition) })
                      }
                    }}
                  />
                  <Label htmlFor={condition} className="cursor-pointer text-sm">{condition}</Label>
                </div>
              ))}
            </div>

            <div className="space-y-2">
              <Label htmlFor="medications">Current Medications (comma-separated)</Label>
              <Textarea
                id="medications"
                placeholder="e.g., Albuterol inhaler, Lisinopril 10mg, Metformin 500mg"
                value={formData.currentMedications}
                onChange={(e) => setFormData({ ...formData, currentMedications: e.target.value })}
                rows={3}
              />
            </div>
          </div>
        )

      case 3:
        return (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold text-foreground">Current Symptoms</h3>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => isSpeaking ? stopSpeaking() : speakText('Please describe your current respiratory symptoms.')}
                aria-label={isSpeaking ? 'Stop speaking' : 'Read aloud'}
              >
                {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              </Button>
            </div>

            {/* Cough */}
            <div className="rounded-lg border border-border p-4 space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="cough"
                  checked={formData.symptoms.cough.present}
                  onCheckedChange={(checked) => setFormData({
                    ...formData,
                    symptoms: { ...formData.symptoms, cough: { ...formData.symptoms.cough, present: checked === true } }
                  })}
                />
                <Label htmlFor="cough" className="font-medium cursor-pointer">Cough</Label>
              </div>
              
              {formData.symptoms.cough.present && (
                <div className="ml-6 grid gap-4 sm:grid-cols-2">
                  <div className="space-y-2">
                    <Label>Type</Label>
                    <Select
                      value={formData.symptoms.cough.type}
                      onValueChange={(value) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, cough: { ...formData.symptoms.cough, type: value } }
                      })}
                    >
                      <SelectTrigger>
                        <SelectValue placeholder="Select type" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="dry">Dry</SelectItem>
                        <SelectItem value="wet">Wet</SelectItem>
                        <SelectItem value="productive">Productive (with mucus)</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label>Frequency</Label>
                    <Select
                      value={formData.symptoms.cough.frequency}
                      onValueChange={(value) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, cough: { ...formData.symptoms.cough, frequency: value } }
                      })}
                    >
                      <SelectTrigger>
                        <SelectValue placeholder="Select frequency" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="occasional">Occasional</SelectItem>
                        <SelectItem value="frequent">Frequent</SelectItem>
                        <SelectItem value="constant">Constant</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="coughDuration">Duration</Label>
                    <Input
                      id="coughDuration"
                      placeholder="e.g., 2 weeks"
                      value={formData.symptoms.cough.duration}
                      onChange={(e) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, cough: { ...formData.symptoms.cough, duration: e.target.value } }
                      })}
                    />
                  </div>
                  <div className="flex items-center space-x-2 pt-6">
                    <Checkbox
                      id="coughNight"
                      checked={formData.symptoms.cough.worsensAtNight}
                      onCheckedChange={(checked) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, cough: { ...formData.symptoms.cough, worsensAtNight: checked === true } }
                      })}
                    />
                    <Label htmlFor="coughNight" className="cursor-pointer text-sm">Worsens at night</Label>
                  </div>
                </div>
              )}
            </div>

            {/* Breathing Difficulty */}
            <div className="rounded-lg border border-border p-4 space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="breathing"
                  checked={formData.symptoms.breathingDifficulty.present}
                  onCheckedChange={(checked) => setFormData({
                    ...formData,
                    symptoms: { ...formData.symptoms, breathingDifficulty: { ...formData.symptoms.breathingDifficulty, present: checked === true } }
                  })}
                />
                <Label htmlFor="breathing" className="font-medium cursor-pointer">Difficulty Breathing / Shortness of Breath</Label>
              </div>
              
              {formData.symptoms.breathingDifficulty.present && (
                <div className="ml-6 space-y-4">
                  <div className="space-y-2">
                    <Label>Severity</Label>
                    <Select
                      value={formData.symptoms.breathingDifficulty.severity}
                      onValueChange={(value) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, breathingDifficulty: { ...formData.symptoms.breathingDifficulty, severity: value } }
                      })}
                    >
                      <SelectTrigger className="w-48">
                        <SelectValue placeholder="Select severity" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="mild">Mild</SelectItem>
                        <SelectItem value="moderate">Moderate</SelectItem>
                        <SelectItem value="severe">Severe</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="flex flex-wrap gap-4">
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="atRest"
                        checked={formData.symptoms.breathingDifficulty.atRest}
                        onCheckedChange={(checked) => setFormData({
                          ...formData,
                          symptoms: { ...formData.symptoms, breathingDifficulty: { ...formData.symptoms.breathingDifficulty, atRest: checked === true } }
                        })}
                      />
                      <Label htmlFor="atRest" className="cursor-pointer text-sm">At rest</Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <Checkbox
                        id="withActivity"
                        checked={formData.symptoms.breathingDifficulty.withActivity}
                        onCheckedChange={(checked) => setFormData({
                          ...formData,
                          symptoms: { ...formData.symptoms, breathingDifficulty: { ...formData.symptoms.breathingDifficulty, withActivity: checked === true } }
                        })}
                      />
                      <Label htmlFor="withActivity" className="cursor-pointer text-sm">With activity</Label>
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Wheezing */}
            <div className="rounded-lg border border-border p-4 space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="wheezing"
                  checked={formData.symptoms.wheezing.present}
                  onCheckedChange={(checked) => setFormData({
                    ...formData,
                    symptoms: { ...formData.symptoms, wheezing: { ...formData.symptoms.wheezing, present: checked === true } }
                  })}
                />
                <Label htmlFor="wheezing" className="font-medium cursor-pointer">Wheezing</Label>
              </div>
              
              {formData.symptoms.wheezing.present && (
                <div className="ml-6 space-y-2">
                  <Label>When does it occur?</Label>
                  <Select
                    value={formData.symptoms.wheezing.timing}
                    onValueChange={(value) => setFormData({
                      ...formData,
                      symptoms: { ...formData.symptoms, wheezing: { ...formData.symptoms.wheezing, timing: value } }
                    })}
                  >
                    <SelectTrigger className="w-48">
                      <SelectValue placeholder="Select timing" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="inspiration">During breathing in</SelectItem>
                      <SelectItem value="expiration">During breathing out</SelectItem>
                      <SelectItem value="both">Both</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              )}
            </div>
          </div>
        )

      case 4:
        return (
          <div className="space-y-6">
            <div className="flex items-center justify-between">
              <h3 className="text-lg font-semibold text-foreground">Additional Symptoms</h3>
              <Button
                variant="ghost"
                size="sm"
                onClick={() => isSpeaking ? stopSpeaking() : speakText('Please provide any additional symptoms you are experiencing.')}
                aria-label={isSpeaking ? 'Stop speaking' : 'Read aloud'}
              >
                {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              </Button>
            </div>

            {/* Chest Pain */}
            <div className="rounded-lg border border-border p-4 space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="chestPain"
                  checked={formData.symptoms.chestPain.present}
                  onCheckedChange={(checked) => setFormData({
                    ...formData,
                    symptoms: { ...formData.symptoms, chestPain: { ...formData.symptoms.chestPain, present: checked === true } }
                  })}
                />
                <Label htmlFor="chestPain" className="font-medium cursor-pointer">Chest Pain</Label>
              </div>
              
              {formData.symptoms.chestPain.present && (
                <div className="ml-6 grid gap-4 sm:grid-cols-2">
                  <div className="space-y-2">
                    <Label htmlFor="painLocation">Location</Label>
                    <Input
                      id="painLocation"
                      placeholder="e.g., center, left side"
                      value={formData.symptoms.chestPain.location}
                      onChange={(e) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, chestPain: { ...formData.symptoms.chestPain, location: e.target.value } }
                      })}
                    />
                  </div>
                  <div className="space-y-2">
                    <Label>Type of pain</Label>
                    <Select
                      value={formData.symptoms.chestPain.type}
                      onValueChange={(value) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, chestPain: { ...formData.symptoms.chestPain, type: value } }
                      })}
                    >
                      <SelectTrigger>
                        <SelectValue placeholder="Select type" />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectItem value="sharp">Sharp</SelectItem>
                        <SelectItem value="dull">Dull</SelectItem>
                        <SelectItem value="pressure">Pressure/Tightness</SelectItem>
                      </SelectContent>
                    </Select>
                  </div>
                  <div className="flex items-center space-x-2 sm:col-span-2">
                    <Checkbox
                      id="painBreathing"
                      checked={formData.symptoms.chestPain.worsensWithBreathing}
                      onCheckedChange={(checked) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, chestPain: { ...formData.symptoms.chestPain, worsensWithBreathing: checked === true } }
                      })}
                    />
                    <Label htmlFor="painBreathing" className="cursor-pointer text-sm">Worsens with breathing</Label>
                  </div>
                </div>
              )}
            </div>

            {/* Fever */}
            <div className="rounded-lg border border-border p-4 space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="fever"
                  checked={formData.symptoms.fever.present}
                  onCheckedChange={(checked) => setFormData({
                    ...formData,
                    symptoms: { ...formData.symptoms, fever: { ...formData.symptoms.fever, present: checked === true } }
                  })}
                />
                <Label htmlFor="fever" className="font-medium cursor-pointer">Fever</Label>
              </div>
              
              {formData.symptoms.fever.present && (
                <div className="ml-6 grid gap-4 sm:grid-cols-2">
                  <div className="space-y-2">
                    <Label htmlFor="temperature">Temperature (°F)</Label>
                    <Input
                      id="temperature"
                      type="number"
                      step="0.1"
                      placeholder="e.g., 101.5"
                      value={formData.symptoms.fever.temperature}
                      onChange={(e) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, fever: { ...formData.symptoms.fever, temperature: e.target.value } }
                      })}
                    />
                  </div>
                  <div className="space-y-2">
                    <Label htmlFor="feverDuration">Duration</Label>
                    <Input
                      id="feverDuration"
                      placeholder="e.g., 3 days"
                      value={formData.symptoms.fever.duration}
                      onChange={(e) => setFormData({
                        ...formData,
                        symptoms: { ...formData.symptoms, fever: { ...formData.symptoms.fever, duration: e.target.value } }
                      })}
                    />
                  </div>
                </div>
              )}
            </div>

            {/* Fatigue */}
            <div className="rounded-lg border border-border p-4 space-y-4">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="fatigue"
                  checked={formData.symptoms.fatigue.present}
                  onCheckedChange={(checked) => setFormData({
                    ...formData,
                    symptoms: { ...formData.symptoms, fatigue: { ...formData.symptoms.fatigue, present: checked === true } }
                  })}
                />
                <Label htmlFor="fatigue" className="font-medium cursor-pointer">Fatigue / Weakness</Label>
              </div>
              
              {formData.symptoms.fatigue.present && (
                <div className="ml-6 space-y-2">
                  <Label>Severity</Label>
                  <Select
                    value={formData.symptoms.fatigue.severity}
                    onValueChange={(value) => setFormData({
                      ...formData,
                      symptoms: { ...formData.symptoms, fatigue: { ...formData.symptoms.fatigue, severity: value } }
                    })}
                  >
                    <SelectTrigger className="w-48">
                      <SelectValue placeholder="Select severity" />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="mild">Mild</SelectItem>
                      <SelectItem value="moderate">Moderate</SelectItem>
                      <SelectItem value="severe">Severe</SelectItem>
                    </SelectContent>
                  </Select>
                </div>
              )}
            </div>

            {/* Other Symptoms */}
            <div className="space-y-2">
              <Label htmlFor="otherSymptoms">Other Symptoms (comma-separated)</Label>
              <Textarea
                id="otherSymptoms"
                placeholder="e.g., runny nose, sore throat, headache, muscle aches"
                value={formData.symptoms.otherSymptoms}
                onChange={(e) => setFormData({
                  ...formData,
                  symptoms: { ...formData.symptoms, otherSymptoms: e.target.value }
                })}
                rows={3}
              />
            </div>
          </div>
        )

      default:
        return null
    }
  }

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <span className="flex h-8 w-8 items-center justify-center rounded-full bg-primary text-primary-foreground text-sm font-bold">
            {step}
          </span>
          Patient Questionnaire
        </CardTitle>
        <CardDescription>
          Step {step} of {totalSteps} - Please answer the following questions about your health
        </CardDescription>
        <Progress value={(step / totalSteps) * 100} className="mt-2" />
      </CardHeader>
      <CardContent>
        {renderStep()}
        
        <div className="mt-8 flex items-center justify-between">
          <Button
            variant="outline"
            onClick={() => setStep(step - 1)}
            disabled={step === 1}
          >
            <ChevronLeft className="mr-2 h-4 w-4" />
            Previous
          </Button>
          <Button onClick={handleNext}>
            {step === totalSteps ? 'Complete Questionnaire' : 'Next'}
            {step !== totalSteps && <ChevronRight className="ml-2 h-4 w-4" />}
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
