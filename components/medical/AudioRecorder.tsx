'use client';

import React from 'react';
import { Mic, StopCircle, Play, Download, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { useAudioRecorder } from '@/hooks/useAudioRecorder';

export function AudioRecorder() {
  const { isRecording, audioUrl, duration, error, startRecording, stopRecording, clearRecording } =
    useAudioRecorder();

  const formatDuration = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-800">
        <div className="flex-1">
          <h3 className="font-semibold text-gray-900 dark:text-white">Audio Recording</h3>
          <p className="text-sm text-gray-600 dark:text-gray-400">Record respiratory sounds</p>
        </div>

        {isRecording && (
          <div className="flex items-center gap-2">
            <div className="animate-pulse rounded-full bg-red-500 p-1.5" />
            <span className="font-mono text-sm font-semibold text-red-500">{formatDuration(duration)}</span>
          </div>
        )}
      </div>

      {error && <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700 dark:bg-red-900/20 dark:text-red-400">{error}</div>}

      <div className="flex gap-2">
        {!isRecording && !audioUrl && (
          <Button onClick={startRecording} variant="default" className="flex-1" disabled={isRecording}>
            <Mic className="mr-2 h-4 w-4" />
            Start Recording
          </Button>
        )}

        {isRecording && (
          <Button onClick={stopRecording} variant="destructive" className="flex-1">
            <StopCircle className="mr-2 h-4 w-4" />
            Stop Recording
          </Button>
        )}

        {!isRecording && audioUrl && (
          <>
            <Button onClick={startRecording} variant="secondary" className="flex-1">
              <Mic className="mr-2 h-4 w-4" />
              Re-record
            </Button>
          </>
        )}
      </div>

      {audioUrl && (
        <div className="space-y-2 rounded-lg bg-gray-50 p-3 dark:bg-gray-900">
          <div className="flex items-center gap-2">
            <Play className="h-4 w-4 text-blue-600" />
            <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Recording captured ({formatDuration(duration)})</span>
          </div>
          <audio src={audioUrl} controls className="w-full" />
          <Button onClick={clearRecording} variant="outline" size="sm" className="w-full">
            <Trash2 className="mr-2 h-3 w-3" />
            Clear Recording
          </Button>
        </div>
      )}
    </div>
  );
}
