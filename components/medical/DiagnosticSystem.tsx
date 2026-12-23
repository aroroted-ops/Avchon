'use client';

import React, { useState } from 'react';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import { AudioRecorder } from './AudioRecorder';
import { VideoRecorder } from './VideoRecorder';
import { SensorRecorder } from './SensorRecorder';
import { DiagnosisResult } from './DiagnosisResult';
import { useAudioRecorder } from '@/hooks/useAudioRecorder';
import { useVideoRecorder } from '@/hooks/useVideoRecorder';
import { useSensorRecorder } from '@/hooks/useSensorRecorder';
import { submitDiagnosis, DiagnosisResponse } from '@/lib/api-client';
import { AUDIO_TYPES, type AudioType } from '@/lib/config';
import { Loader2, Wind, Activity } from 'lucide-react';
import { toast } from 'sonner';

export function DiagnosticSystem() {
  // The recorders' state lives here and is passed down, so this component can submit it
  const audioRecorder = useAudioRecorder();
  const videoRecorder = useVideoRecorder();
  const sensorRecorder = useSensorRecorder();

  const [audioType, setAudioType] = useState<AudioType>('lung');
  const [result, setResult] = useState<DiagnosisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('input');

  const hasAudio = audioRecorder.audioBlob !== null;
  const hasVideo = videoRecorder.videoBlob !== null;
  const hasSensor = sensorRecorder.sensorData !== null;
  const hasAnyInput = hasAudio || hasVideo || hasSensor;
  const isRecording = audioRecorder.isRecording || videoRecorder.isRecording || sensorRecorder.isRecording;
  const coughOnly = hasAudio && audioType === 'cough' && !hasVideo && !hasSensor;

  const handleDiagnose = async () => {
    if (!hasAnyInput) {
      toast.error('Please record or upload at least one input (audio, video, or sensor)');
      return;
    }

    setLoading(true);
    try {
      const response = await submitDiagnosis({
        audioFile: audioRecorder.audioBlob || undefined,
        audioFileName: audioRecorder.audioFileName || undefined,
        audioType,
        videoFile: videoRecorder.videoBlob || undefined,
        sensorData: sensorRecorder.sensorData || undefined,
      });

      setResult(response);
      setActiveTab('results');
      if (response.mock) {
        toast.warning('No trained model was available for these inputs: the result is a placeholder');
      } else {
        toast.success(coughOnly ? 'Cough analysed' : 'Analysis complete');
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to get diagnosis';
      toast.error(message);
      console.error('Diagnosis error:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    audioRecorder.clearRecording();
    videoRecorder.clearRecording();
    sensorRecorder.clearRecording();
    setResult(null);
    setActiveTab('input');
  };

  return (
    <div className="mx-auto max-w-4xl space-y-6 py-8">
      <div className="space-y-2">
        <h1 className="text-3xl font-bold text-gray-900 dark:text-white">Respiratory Diagnostics System</h1>
        <p className="text-lg text-gray-600 dark:text-gray-400">
          Record breathing or a cough, and optionally video and motion data, for an AI analysis of respiratory sounds
        </p>
      </div>

      <Tabs value={activeTab} onValueChange={setActiveTab}>
        <TabsList className="grid w-full grid-cols-2">
          <TabsTrigger value="input">Data Input</TabsTrigger>
          <TabsTrigger value="results" disabled={!result}>
            Results
          </TabsTrigger>
        </TabsList>

        <TabsContent value="input" className="space-y-6">
          <Tabs defaultValue="audio" className="w-full">
            <TabsList className="grid w-full grid-cols-3">
              <TabsTrigger value="audio">Audio{hasAudio ? ' ✓' : ''}</TabsTrigger>
              <TabsTrigger value="video">Video{hasVideo ? ' ✓' : ''}</TabsTrigger>
              <TabsTrigger value="sensor">Sensor{hasSensor ? ' ✓' : ''}</TabsTrigger>
            </TabsList>

            <TabsContent value="audio" className="space-y-4">
              <div>
                <div className="mb-2 text-sm font-medium text-gray-700 dark:text-gray-300">What are you recording?</div>
                <div className="grid grid-cols-2 gap-2" role="radiogroup" aria-label="Audio type">
                  {(['lung', 'cough'] as const).map((t) => (
                    <Button
                      key={t}
                      type="button"
                      role="radio"
                      aria-checked={audioType === t}
                      variant={audioType === t ? 'default' : 'outline'}
                      onClick={() => setAudioType(t)}
                      disabled={audioRecorder.isRecording}
                    >
                      {t === 'lung' ? <Wind className="mr-2 h-4 w-4" /> : <Activity className="mr-2 h-4 w-4" />}
                      {AUDIO_TYPES[t].label}
                    </Button>
                  ))}
                </div>
              </div>
              <Card className="p-6">
                <AudioRecorder recorder={audioRecorder} hint={AUDIO_TYPES[audioType].hint} />
              </Card>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                {audioType === 'lung'
                  ? 'Breathing is analysed for signs of chronic disease or infection, and for crackles and wheezes.'
                  : 'A cough is described as dry or wet. It does not produce a diagnosis on its own.'}
              </p>
            </TabsContent>

            <TabsContent value="video" className="space-y-4">
              <Card className="p-6">
                <VideoRecorder recorder={videoRecorder} />
              </Card>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Record chest movement and breathing patterns. Keep the camera steady and well-lit. The video model is not
                trained on real data yet, so video is not used in the result.
              </p>
            </TabsContent>

            <TabsContent value="sensor" className="space-y-4">
              <Card className="p-6">
                <SensorRecorder recorder={sensorRecorder} />
              </Card>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Use the device accelerometer to capture breathing movement (phones only). The sensor model is not trained
                on real data yet, so sensor data is not used in the result.
              </p>
            </TabsContent>
          </Tabs>

          <div className="flex gap-3">
            <Button
              onClick={handleDiagnose}
              disabled={!hasAnyInput || loading || isRecording}
              className="flex-1"
              size="lg"
            >
              {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              {loading ? 'Analyzing...' : coughOnly ? 'Analyse Cough' : 'Get Diagnosis'}
            </Button>
            {hasAnyInput && (
              <Button onClick={handleReset} variant="outline" size="lg">
                Clear All
              </Button>
            )}
          </div>

          <Card className="bg-blue-50 p-4 dark:bg-blue-900/20">
            <h3 className="font-semibold text-blue-900 dark:text-blue-300">Tips for Best Results</h3>
            <ul className="mt-2 space-y-1 text-sm text-blue-800 dark:text-blue-400">
              <li>• Record in a quiet room, with no music, talking or fan noise</li>
              <li>• Breathing: 20–30 seconds of slow, deep breaths, mic close to the mouth or against the chest</li>
              <li>• A digital stethoscope recording (upload it) is closest to what the model was trained on</li>
              <li>• Cough: a few natural coughs, mic about 30 cm away</li>
            </ul>
          </Card>
        </TabsContent>

        <TabsContent value="results" className="space-y-6">
          {result && <DiagnosisResult result={result} loading={loading} />}

          <div className="flex gap-3">
            <Button onClick={handleReset} variant="outline" className="flex-1">
              New Diagnosis
            </Button>
          </div>
        </TabsContent>
      </Tabs>
    </div>
  );
}
