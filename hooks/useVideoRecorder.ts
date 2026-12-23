// Video recording hook
import { useRef, useState, useCallback } from 'react';

export interface VideoRecorderState {
  isRecording: boolean;
  videoUrl: string | null;
  videoBlob: Blob | null;
  duration: number;
  error: string | null;
}

export function useVideoRecorder() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [state, setState] = useState<VideoRecorderState>({
    isRecording: false,
    videoUrl: null,
    videoBlob: null,
    duration: 0,
    error: null,
  });

  const [duration, setDuration] = useState(0);
  const timerRef = useRef<NodeJS.Timeout | null>(null);

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      });

      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }

      // Chrome/Firefox may not record MP4; use the first container the browser supports
      const mimeType = ['video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find(
        (t) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported?.(t),
      );
      const mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;
      chunksRef.current = [];

      mediaRecorder.ondataavailable = (e) => {
        chunksRef.current.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: mediaRecorder.mimeType || mimeType || 'video/webm' });
        const url = URL.createObjectURL(blob);

        setState((prev) => ({
          ...prev,
          videoUrl: url,
          videoBlob: blob,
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
      const message = error instanceof Error ? error.message : 'Failed to start video recording';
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

      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }

      setState((prev) => ({
        ...prev,
        isRecording: false,
        duration,
      }));
    }
  }, [state.isRecording, duration]);

  const clearRecording = useCallback(() => {
    if (state.videoUrl) {
      URL.revokeObjectURL(state.videoUrl);
    }
    setState({
      isRecording: false,
      videoUrl: null,
      videoBlob: null,
      duration: 0,
      error: null,
    });
    setDuration(0);
  }, [state.videoUrl]);

  return {
    ...state,
    duration,
    videoRef,
    startRecording,
    stopRecording,
    clearRecording,
  };
}

export type VideoRecorderControls = ReturnType<typeof useVideoRecorder>;
