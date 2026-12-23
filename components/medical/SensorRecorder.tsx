'use client';

import React from 'react';
import { Activity, Play, Square, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { SensorRecorderControls } from '@/hooks/useSensorRecorder';

interface SensorRecorderProps {
  /** Recorder state owned by the parent, so the parent can submit the data */
  recorder: SensorRecorderControls;
}

export function SensorRecorder({ recorder }: SensorRecorderProps) {
  const { isRecording, sensorData, duration, error, startRecording, stopRecording, clearRecording } =
    recorder;

  const formatDuration = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  const dataPoints = sensorData ? sensorData.x.length : 0;

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-800">
        <div className="flex-1">
          <h3 className="font-semibold text-gray-900 dark:text-white">Sensor Data (Motion)</h3>
          <p className="text-sm text-gray-600 dark:text-gray-400">Record device accelerometer data</p>
        </div>

        {isRecording && (
          <div className="flex items-center gap-2">
            <div className="animate-pulse rounded-full bg-blue-500 p-1.5" />
            <span className="font-mono text-sm font-semibold text-blue-500">{formatDuration(duration)}</span>
          </div>
        )}
      </div>

      {error && <div className="rounded-lg bg-yellow-50 p-3 text-sm text-yellow-700 dark:bg-yellow-900/20 dark:text-yellow-400">{error}</div>}

      <div className="flex gap-2">
        {!isRecording && !sensorData && (
          <Button onClick={startRecording} variant="default" className="flex-1">
            <Activity className="mr-2 h-4 w-4" />
            Start Sensor Recording
          </Button>
        )}

        {isRecording && (
          <Button onClick={stopRecording} variant="destructive" className="flex-1">
            <Square className="mr-2 h-4 w-4" />
            Stop Recording
          </Button>
        )}

        {!isRecording && sensorData && (
          <Button onClick={startRecording} variant="secondary" className="flex-1">
            <Activity className="mr-2 h-4 w-4" />
            Re-record
          </Button>
        )}
      </div>

      {sensorData && (
        <div className="space-y-2 rounded-lg bg-blue-50 p-3 dark:bg-blue-900/20">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Play className="h-4 w-4 text-blue-600" />
              <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Sensor data captured</span>
            </div>
            <Button onClick={clearRecording} variant="outline" size="sm">
              <Trash2 className="h-3 w-3" />
            </Button>
          </div>
          <div className="grid grid-cols-3 gap-2 text-xs">
            <div className="rounded bg-white p-2 dark:bg-gray-800">
              <div className="font-semibold text-gray-600 dark:text-gray-400">X-axis</div>
              <div className="text-gray-700 dark:text-gray-300">{dataPoints} points</div>
            </div>
            <div className="rounded bg-white p-2 dark:bg-gray-800">
              <div className="font-semibold text-gray-600 dark:text-gray-400">Y-axis</div>
              <div className="text-gray-700 dark:text-gray-300">{dataPoints} points</div>
            </div>
            <div className="rounded bg-white p-2 dark:bg-gray-800">
              <div className="font-semibold text-gray-600 dark:text-gray-400">Z-axis</div>
              <div className="text-gray-700 dark:text-gray-300">{dataPoints} points</div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
