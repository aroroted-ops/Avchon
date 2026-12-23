'use client';

import React from 'react';
import { Video, StopCircle, Play, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { VideoRecorderControls } from '@/hooks/useVideoRecorder';

interface VideoRecorderProps {
  /** Recorder state owned by the parent, so the parent can submit the recording */
  recorder: VideoRecorderControls;
}

export function VideoRecorder({ recorder }: VideoRecorderProps) {
  const { isRecording, videoUrl, videoRef, duration, error, startRecording, stopRecording, clearRecording } =
    recorder;

  const formatDuration = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-800">
        <div className="flex-1">
          <h3 className="font-semibold text-gray-900 dark:text-white">Video Recording</h3>
          <p className="text-sm text-gray-600 dark:text-gray-400">Record breathing patterns and chest movement</p>
        </div>

        {isRecording && (
          <div className="flex items-center gap-2">
            <div className="animate-pulse rounded-full bg-red-500 p-1.5" />
            <span className="font-mono text-sm font-semibold text-red-500">{formatDuration(duration)}</span>
          </div>
        )}
      </div>

      {error && <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700 dark:bg-red-900/20 dark:text-red-400">{error}</div>}

      <div className="aspect-video overflow-hidden rounded-lg border border-gray-200 bg-gray-900 dark:border-gray-700">
        {!videoUrl ? (
          <video ref={videoRef} className="h-full w-full object-cover" />
        ) : (
          <video src={videoUrl} controls className="h-full w-full object-cover" />
        )}
      </div>

      <div className="flex gap-2">
        {!isRecording && !videoUrl && (
          <Button onClick={startRecording} variant="default" className="flex-1">
            <Video className="mr-2 h-4 w-4" />
            Start Recording
          </Button>
        )}

        {isRecording && (
          <Button onClick={stopRecording} variant="destructive" className="flex-1">
            <StopCircle className="mr-2 h-4 w-4" />
            Stop Recording
          </Button>
        )}

        {!isRecording && videoUrl && (
          <>
            <Button onClick={startRecording} variant="secondary" className="flex-1">
              <Video className="mr-2 h-4 w-4" />
              Re-record
            </Button>
          </>
        )}
      </div>

      {videoUrl && (
        <div className="rounded-lg bg-gray-50 p-3 dark:bg-gray-900">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Play className="h-4 w-4 text-blue-600" />
              <span className="text-sm font-medium text-gray-700 dark:text-gray-300">Recording captured ({formatDuration(duration)})</span>
            </div>
            <Button onClick={clearRecording} variant="outline" size="sm">
              <Trash2 className="h-3 w-3" />
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}
