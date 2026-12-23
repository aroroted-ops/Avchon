'use client';

import React, { useRef } from 'react';
import { Mic, StopCircle, Play, Trash2, Upload } from 'lucide-react';
import { Button } from '@/components/ui/button';
import type { AudioRecorderControls } from '@/hooks/useAudioRecorder';

interface AudioRecorderProps {
  /** Recorder state owned by the parent, so the parent can submit the recording */
  recorder: AudioRecorderControls;
  /** Short hint under the title, e.g. what to record */
  hint?: string;
}

export function AudioRecorder({ recorder, hint = 'Record respiratory sounds or upload a recording' }: AudioRecorderProps) {
  const { isRecording, audioUrl, audioFileName, source, duration, error, startRecording, stopRecording, loadFile, clearRecording } =
    recorder;
  const fileInputRef = useRef<HTMLInputElement>(null);

  const formatDuration = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };

  const onFileChosen = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) loadFile(file);
    e.target.value = ''; // allow choosing the same file again
  };

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between rounded-lg border border-gray-200 bg-white p-4 dark:border-gray-700 dark:bg-gray-800">
        <div className="flex-1">
          <h3 className="font-semibold text-gray-900 dark:text-white">Audio</h3>
          <p className="text-sm text-gray-600 dark:text-gray-400">{hint}</p>
        </div>

        {isRecording && (
          <div className="flex items-center gap-2">
            <div className="animate-pulse rounded-full bg-red-500 p-1.5" />
            <span className="font-mono text-sm font-semibold text-red-500">{formatDuration(duration)}</span>
          </div>
        )}
      </div>

      {error && <div className="rounded-lg bg-red-50 p-3 text-sm text-red-700 dark:bg-red-900/20 dark:text-red-400">{error}</div>}

      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,.wav,.webm,.ogg,.m4a,.mp3,.flac"
        className="hidden"
        onChange={onFileChosen}
      />

      <div className="flex gap-2">
        {!isRecording && (
          <Button onClick={startRecording} variant={audioUrl ? 'secondary' : 'default'} className="flex-1">
            <Mic className="mr-2 h-4 w-4" />
            {audioUrl ? 'Record again' : 'Start Recording'}
          </Button>
        )}

        {isRecording && (
          <Button onClick={stopRecording} variant="destructive" className="flex-1">
            <StopCircle className="mr-2 h-4 w-4" />
            Stop Recording
          </Button>
        )}

        {!isRecording && (
          <Button onClick={() => fileInputRef.current?.click()} variant="outline" className="flex-1">
            <Upload className="mr-2 h-4 w-4" />
            Upload audio file
          </Button>
        )}
      </div>

      {audioUrl && !isRecording && (
        <div className="space-y-2 rounded-lg bg-gray-50 p-3 dark:bg-gray-900">
          <div className="flex items-center gap-2">
            <Play className="h-4 w-4 text-blue-600" />
            <span className="text-sm font-medium text-gray-700 dark:text-gray-300">
              {source === 'upload' ? `File: ${audioFileName}` : 'Recording captured'}
              {duration > 0 && ` (${formatDuration(duration)})`}
            </span>
          </div>
          {source === 'recording' && duration > 0 && duration < 10 && (
            <p className="text-xs text-amber-700 dark:text-amber-400">
              Short recording. 20–30 seconds gives the model more to work with.
            </p>
          )}
          <audio src={audioUrl} controls className="w-full" />
          <Button onClick={clearRecording} variant="outline" size="sm" className="w-full">
            <Trash2 className="mr-2 h-3 w-3" />
            Remove audio
          </Button>
        </div>
      )}
    </div>
  );
}
