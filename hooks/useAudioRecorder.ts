// Audio recording hook
import { useRef, useState, useCallback } from 'react';

export interface AudioRecorderState {
  isRecording: boolean;
  audioUrl: string | null;
  audioBlob: Blob | null;
  duration: number;
  error: string | null;
}

export function useAudioRecorder() {
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioContextRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [state, setState] = useState<AudioRecorderState>({
    isRecording: false,
    audioUrl: null,
    audioBlob: null,
    duration: 0,
    error: null,
  });

  const [duration, setDuration] = useState(0);
  const timerRef = useRef<NodeJS.Timeout | null>(null);

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const mediaRecorder = new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;
      chunksRef.current = [];

      mediaRecorder.ondataavailable = (e) => {
        chunksRef.current.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: 'audio/wav' });
        const url = URL.createObjectURL(blob);

        setState((prev) => ({
          ...prev,
          audioUrl: url,
          audioBlob: blob,
          isRecording: false,
        }));

        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start();
      setDuration(0);

      timerRef.current = setInterval(() => {
        setDuration((prev) => prev + 1);
      }, 1000);

      setState((prev) => ({
        ...prev,
        isRecording: true,
        error: null,
      }));
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to start recording';
      setState((prev) => ({
        ...prev,
        error: message,
      }));
    }
  }, []);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && state.isRecording) {
      mediaRecorderRef.current.stop();

      if (timerRef.current) {
        clearInterval(timerRef.current);
      }

      setState((prev) => ({
        ...prev,
        isRecording: false,
        duration,
      }));
    }
  }, [state.isRecording, duration]);

  const clearRecording = useCallback(() => {
    if (state.audioUrl) {
      URL.revokeObjectURL(state.audioUrl);
    }
    setState({
      isRecording: false,
      audioUrl: null,
      audioBlob: null,
      duration: 0,
      error: null,
    });
    setDuration(0);
  }, [state.audioUrl]);

  return {
    ...state,
    duration,
    startRecording,
    stopRecording,
    clearRecording,
  };
}
