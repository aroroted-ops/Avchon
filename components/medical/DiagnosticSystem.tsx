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
import { Loader2 } from 'lucide-react';
import { toast } from 'sonner';

export function DiagnosticSystem() {
  const audioRecorder = useAudioRecorder();
  const videoRecorder = useVideoRecorder();
  const sensorRecorder = useSensorRecorder();

  const [result, setResult] = useState<DiagnosisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [activeTab, setActiveTab] = useState('input');

  const hasAudio = audioRecorder.audioBlob !== null;
  const hasVideo = videoRecorder.videoBlob !== null;
  const hasSensor = sensorRecorder.sensorData !== null;
  const hasAnyInput = hasAudio || hasVideo || hasSensor;

  const handleDiagnose = async () => {
    if (!hasAnyInput) {
      toast.error('Please record or upload at least one input (audio, video, or sensor)');
      return;
    }

    setLoading(true);
    try {
      const response = await submitDiagnosis({
        audioFile: audioRecorder.audioBlob || undefined,
        videoFile: videoRecorder.videoBlob || undefined,
        sensorData: sensorRecorder.sensorData || undefined,
      });

      setResult(response);
      setActiveTab('results');
      toast.success('Diagnosis completed successfully');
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
          Record audio, video, and sensor data to receive AI-powered respiratory condition diagnosis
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
              <TabsTrigger value="audio">Audio</TabsTrigger>
              <TabsTrigger value="video">Video</TabsTrigger>
              <TabsTrigger value="sensor">Sensor</TabsTrigger>
            </TabsList>

            <TabsContent value="audio" className="space-y-4">
              <Card className="p-6">
                <AudioRecorder />
              </Card>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Record at least 10 seconds of respiratory sounds (breathing, coughing) in a quiet environment.
              </p>
            </TabsContent>

            <TabsContent value="video" className="space-y-4">
              <Card className="p-6">
                <VideoRecorder />
              </Card>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Record chest movement and breathing patterns. Keep the camera steady and well-lit.
              </p>
            </TabsContent>

            <TabsContent value="sensor" className="space-y-4">
              <Card className="p-6">
                <SensorRecorder />
              </Card>
              <p className="text-sm text-gray-600 dark:text-gray-400">
                Use device accelerometer to capture breathing vibrations. Requires motion sensor access.
              </p>
            </TabsContent>
          </Tabs>

          <div className="flex gap-3">
            <Button
              onClick={handleDiagnose}
              disabled={!hasAnyInput || loading}
              className="flex-1"
              size="lg"
            >
              {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              {loading ? 'Analyzing...' : 'Get Diagnosis'}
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
              <li>• Record in a quiet environment</li>
              <li>• Keep recordings 10-30 seconds long</li>
              <li>• Use multiple modalities (audio + video) for better accuracy</li>
              <li>• Ensure good lighting and camera stability</li>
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
