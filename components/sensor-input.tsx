'use client'

import { useState, useCallback, useEffect } from 'react'
import { useDiagnostic } from '@/lib/diagnostic-context'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Badge } from '@/components/ui/badge'
import { Slider } from '@/components/ui/slider'
import { Switch } from '@/components/ui/switch'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { 
  Heart, 
  Thermometer, 
  Wind, 
  Activity, 
  Bluetooth, 
  Check, 
  AlertTriangle,
  Volume2,
  VolumeOff,
  RefreshCw
} from 'lucide-react'
import type { SensorData } from '@/lib/types'

interface SensorInputProps {
  onComplete: () => void
}

interface VitalReading {
  value: number
  status: 'normal' | 'warning' | 'critical'
  timestamp: Date
}

export function SensorInput({ onComplete }: SensorInputProps) {
  const { addSensorReading, updatePatientData, isSpeaking, setIsSpeaking } = useDiagnostic()
  
  const [manualMode, setManualMode] = useState(true)
  const [isSimulating, setIsSimulating] = useState(false)
  
  const [spo2, setSpo2] = useState<VitalReading | null>(null)
  const [pulseRate, setPulseRate] = useState<VitalReading | null>(null)
  const [temperature, setTemperature] = useState<VitalReading | null>(null)
  const [peakFlow, setPeakFlow] = useState<VitalReading | null>(null)
  
  const [manualSpo2, setManualSpo2] = useState('')
  const [manualPulse, setManualPulse] = useState('')
  const [manualTemp, setManualTemp] = useState('')
  const [manualPeakFlow, setManualPeakFlow] = useState('')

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

  const getStatus = (type: 'spo2' | 'pulse' | 'temp' | 'peakFlow', value: number): 'normal' | 'warning' | 'critical' => {
    switch (type) {
      case 'spo2':
        if (value >= 95) return 'normal'
        if (value >= 90) return 'warning'
        return 'critical'
      case 'pulse':
        if (value >= 60 && value <= 100) return 'normal'
        if (value >= 50 && value <= 120) return 'warning'
        return 'critical'
      case 'temp':
        if (value >= 97 && value <= 99) return 'normal'
        if (value >= 95 && value <= 100.4) return 'warning'
        return 'critical'
      case 'peakFlow':
        // Assuming 80% or more of predicted is normal
        if (value >= 400) return 'normal'
        if (value >= 300) return 'warning'
        return 'critical'
      default:
        return 'normal'
    }
  }

  const simulateBluetoothConnection = async () => {
    setIsSimulating(true)
    
    // Simulate device connection delay
    await new Promise(resolve => setTimeout(resolve, 1500))
    
    // Simulate receiving data over time
    const simulateSpo2 = () => {
      const value = 94 + Math.floor(Math.random() * 6) // 94-99%
      setSpo2({ value, status: getStatus('spo2', value), timestamp: new Date() })
    }
    
    const simulatePulse = () => {
      const value = 65 + Math.floor(Math.random() * 35) // 65-100 bpm
      setPulseRate({ value, status: getStatus('pulse', value), timestamp: new Date() })
    }
    
    const simulateTemp = () => {
      const value = 97.5 + Math.random() * 2.5 // 97.5-100°F
      setTemperature({ value: Math.round(value * 10) / 10, status: getStatus('temp', value), timestamp: new Date() })
    }
    
    simulateSpo2()
    await new Promise(resolve => setTimeout(resolve, 500))
    simulatePulse()
    await new Promise(resolve => setTimeout(resolve, 500))
    simulateTemp()
    
    setIsSimulating(false)
  }

  const handleManualSubmit = () => {
    const spo2Value = parseFloat(manualSpo2)
    const pulseValue = parseFloat(manualPulse)
    const tempValue = parseFloat(manualTemp)
    const peakFlowValue = parseFloat(manualPeakFlow)
    
    if (manualSpo2 && !isNaN(spo2Value)) {
      setSpo2({ value: spo2Value, status: getStatus('spo2', spo2Value), timestamp: new Date() })
    }
    if (manualPulse && !isNaN(pulseValue)) {
      setPulseRate({ value: pulseValue, status: getStatus('pulse', pulseValue), timestamp: new Date() })
    }
    if (manualTemp && !isNaN(tempValue)) {
      setTemperature({ value: tempValue, status: getStatus('temp', tempValue), timestamp: new Date() })
    }
    if (manualPeakFlow && !isNaN(peakFlowValue)) {
      setPeakFlow({ value: peakFlowValue, status: getStatus('peakFlow', peakFlowValue), timestamp: new Date() })
    }
  }

  const handleComplete = () => {
    const sensorData: SensorData = {
      timestamp: new Date(),
      pulseOximetry: spo2 && pulseRate ? {
        spo2: spo2.value,
        pulseRate: pulseRate.value,
        perfusionIndex: 0.5 + Math.random() * 4.5,
      } : undefined,
      temperature: temperature ? {
        value: temperature.value,
        unit: 'fahrenheit',
      } : undefined,
      peakFlowMeter: peakFlow ? {
        value: peakFlow.value,
        unit: 'L/min',
        predicted: 500,
        percentPredicted: Math.round((peakFlow.value / 500) * 100),
      } : undefined,
    }
    
    addSensorReading(sensorData)
    
    // Also update vital signs in patient data
    updatePatientData({
      vitalSigns: {
        heartRate: pulseRate?.value,
        oxygenSaturation: spo2?.value,
        temperature: temperature?.value,
      }
    })
    
    onComplete()
  }

  const getStatusColor = (status: 'normal' | 'warning' | 'critical') => {
    switch (status) {
      case 'normal':
        return 'border-green-200 bg-green-50 dark:border-green-900 dark:bg-green-950'
      case 'warning':
        return 'border-yellow-200 bg-yellow-50 dark:border-yellow-900 dark:bg-yellow-950'
      case 'critical':
        return 'border-red-200 bg-red-50 dark:border-red-900 dark:bg-red-950'
    }
  }

  const getStatusBadge = (status: 'normal' | 'warning' | 'critical') => {
    switch (status) {
      case 'normal':
        return <Badge className="bg-green-500 text-white">Normal</Badge>
      case 'warning':
        return <Badge className="bg-yellow-500 text-white">Warning</Badge>
      case 'critical':
        return <Badge variant="destructive">Critical</Badge>
    }
  }

  const hasAnyReading = spo2 || pulseRate || temperature || peakFlow

  return (
    <Card className="w-full">
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Activity className="h-5 w-5 text-primary" />
          Sensor & Vital Signs Input
        </CardTitle>
        <CardDescription>
          Connect devices or manually enter vital sign readings
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Mode Toggle */}
        <div className="flex items-center justify-between rounded-lg bg-muted/50 p-4">
          <div className="flex items-center gap-3">
            <span className={`text-sm ${manualMode ? 'text-muted-foreground' : 'font-medium'}`}>
              Device Mode
            </span>
            <Switch
              checked={manualMode}
              onCheckedChange={setManualMode}
              aria-label="Toggle input mode"
            />
            <span className={`text-sm ${manualMode ? 'font-medium' : 'text-muted-foreground'}`}>
              Manual Entry
            </span>
          </div>
          <Button
            variant="ghost"
            size="sm"
            onClick={() => isSpeaking ? stopSpeaking() : speakText('Enter your vital signs using connected devices or manual input. Include oxygen saturation, pulse rate, temperature, and peak flow if available.')}
            aria-label={isSpeaking ? 'Stop speaking' : 'Read instructions'}
          >
            {isSpeaking ? <VolumeOff className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
          </Button>
        </div>

        {/* Device Mode */}
        {!manualMode && (
          <div className="space-y-4">
            <Alert>
              <Bluetooth className="h-4 w-4" />
              <AlertTitle>Bluetooth Device Connection</AlertTitle>
              <AlertDescription>
                Connect your pulse oximeter, thermometer, or peak flow meter via Bluetooth.
                For this demo, we&apos;ll simulate device readings.
              </AlertDescription>
            </Alert>
            
            <Button
              onClick={simulateBluetoothConnection}
              disabled={isSimulating}
              className="w-full"
            >
              {isSimulating ? (
                <>
                  <RefreshCw className="mr-2 h-4 w-4 animate-spin" />
                  Connecting to Devices...
                </>
              ) : (
                <>
                  <Bluetooth className="mr-2 h-4 w-4" />
                  Simulate Device Connection
                </>
              )}
            </Button>
          </div>
        )}

        {/* Manual Entry Mode */}
        {manualMode && (
          <div className="grid gap-6 sm:grid-cols-2">
            {/* SpO2 */}
            <div className="space-y-2">
              <Label htmlFor="spo2" className="flex items-center gap-2">
                <Wind className="h-4 w-4 text-blue-500" />
                Oxygen Saturation (SpO2)
              </Label>
              <div className="flex gap-2">
                <Input
                  id="spo2"
                  type="number"
                  placeholder="e.g., 98"
                  value={manualSpo2}
                  onChange={(e) => setManualSpo2(e.target.value)}
                  min={70}
                  max={100}
                  className="flex-1"
                />
                <span className="flex items-center text-muted-foreground">%</span>
              </div>
              <p className="text-xs text-muted-foreground">Normal range: 95-100%</p>
            </div>

            {/* Pulse Rate */}
            <div className="space-y-2">
              <Label htmlFor="pulse" className="flex items-center gap-2">
                <Heart className="h-4 w-4 text-red-500" />
                Pulse Rate
              </Label>
              <div className="flex gap-2">
                <Input
                  id="pulse"
                  type="number"
                  placeholder="e.g., 72"
                  value={manualPulse}
                  onChange={(e) => setManualPulse(e.target.value)}
                  min={30}
                  max={200}
                  className="flex-1"
                />
                <span className="flex items-center text-muted-foreground">bpm</span>
              </div>
              <p className="text-xs text-muted-foreground">Normal range: 60-100 bpm</p>
            </div>

            {/* Temperature */}
            <div className="space-y-2">
              <Label htmlFor="temp" className="flex items-center gap-2">
                <Thermometer className="h-4 w-4 text-orange-500" />
                Body Temperature
              </Label>
              <div className="flex gap-2">
                <Input
                  id="temp"
                  type="number"
                  step="0.1"
                  placeholder="e.g., 98.6"
                  value={manualTemp}
                  onChange={(e) => setManualTemp(e.target.value)}
                  min={95}
                  max={106}
                  className="flex-1"
                />
                <span className="flex items-center text-muted-foreground">°F</span>
              </div>
              <p className="text-xs text-muted-foreground">Normal range: 97-99°F</p>
            </div>

            {/* Peak Flow */}
            <div className="space-y-2">
              <Label htmlFor="peakFlow" className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-purple-500" />
                Peak Flow (if available)
              </Label>
              <div className="flex gap-2">
                <Input
                  id="peakFlow"
                  type="number"
                  placeholder="e.g., 450"
                  value={manualPeakFlow}
                  onChange={(e) => setManualPeakFlow(e.target.value)}
                  min={100}
                  max={800}
                  className="flex-1"
                />
                <span className="flex items-center text-muted-foreground">L/min</span>
              </div>
              <p className="text-xs text-muted-foreground">Varies by age, height, and gender</p>
            </div>
          </div>
        )}

        {manualMode && (
          <Button onClick={handleManualSubmit} variant="secondary" className="w-full">
            Record Readings
          </Button>
        )}

        {/* Current Readings Display */}
        {hasAnyReading && (
          <div className="space-y-4">
            <h4 className="font-medium">Current Readings</h4>
            <div className="grid gap-4 sm:grid-cols-2">
              {spo2 && (
                <div className={`rounded-lg border p-4 ${getStatusColor(spo2.status)}`}>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Wind className="h-5 w-5 text-blue-500" />
                      <span className="font-medium">SpO2</span>
                    </div>
                    {getStatusBadge(spo2.status)}
                  </div>
                  <p className="mt-2 text-3xl font-bold">{spo2.value}%</p>
                  <p className="text-xs text-muted-foreground mt-1">
                    Recorded at {spo2.timestamp.toLocaleTimeString()}
                  </p>
                </div>
              )}

              {pulseRate && (
                <div className={`rounded-lg border p-4 ${getStatusColor(pulseRate.status)}`}>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Heart className="h-5 w-5 text-red-500" />
                      <span className="font-medium">Pulse Rate</span>
                    </div>
                    {getStatusBadge(pulseRate.status)}
                  </div>
                  <p className="mt-2 text-3xl font-bold">{pulseRate.value} <span className="text-lg font-normal">bpm</span></p>
                  <p className="text-xs text-muted-foreground mt-1">
                    Recorded at {pulseRate.timestamp.toLocaleTimeString()}
                  </p>
                </div>
              )}

              {temperature && (
                <div className={`rounded-lg border p-4 ${getStatusColor(temperature.status)}`}>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Thermometer className="h-5 w-5 text-orange-500" />
                      <span className="font-medium">Temperature</span>
                    </div>
                    {getStatusBadge(temperature.status)}
                  </div>
                  <p className="mt-2 text-3xl font-bold">{temperature.value}°F</p>
                  <p className="text-xs text-muted-foreground mt-1">
                    Recorded at {temperature.timestamp.toLocaleTimeString()}
                  </p>
                </div>
              )}

              {peakFlow && (
                <div className={`rounded-lg border p-4 ${getStatusColor(peakFlow.status)}`}>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <Activity className="h-5 w-5 text-purple-500" />
                      <span className="font-medium">Peak Flow</span>
                    </div>
                    {getStatusBadge(peakFlow.status)}
                  </div>
                  <p className="mt-2 text-3xl font-bold">{peakFlow.value} <span className="text-lg font-normal">L/min</span></p>
                  <p className="text-xs text-muted-foreground mt-1">
                    Recorded at {peakFlow.timestamp.toLocaleTimeString()}
                  </p>
                </div>
              )}
            </div>
          </div>
        )}

        {/* Warning for critical readings */}
        {(spo2?.status === 'critical' || pulseRate?.status === 'critical' || temperature?.status === 'critical') && (
          <Alert variant="destructive">
            <AlertTriangle className="h-4 w-4" />
            <AlertTitle>Critical Reading Detected</AlertTitle>
            <AlertDescription>
              One or more vital signs are in the critical range. If you are experiencing a medical emergency, 
              please call emergency services immediately.
            </AlertDescription>
          </Alert>
        )}

        <div className="mt-8 flex justify-end">
          <Button onClick={handleComplete}>
            Continue to AI Analysis
          </Button>
        </div>
      </CardContent>
    </Card>
  )
}
