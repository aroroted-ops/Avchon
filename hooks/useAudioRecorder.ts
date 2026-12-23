// Audio recording hook: microphone capture or an uploaded audio file
import { useRef, useState, useCallback, useEffect } from 'react';

export interface AudioRecorderState {
  isRecording: boolean;
  audioUrl: string | null;
  audioBlob: Blob | null;
  /** File name sent to the backend; its extension tells the server how to decode it */
  audioFileName: string | null;
  /** 'recording' from the microphone, 'upload' from a chosen file */
  source: 'recording' | 'upload' | null;
  duration: number;
  error: string | null;
}

// Browsers can't record WAV; pick the first container they support.
const RECORDING_TYPES = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/mp4'];

function pickMimeType(): string | undefined {
  if (typeof MediaRecorder === 'undefined' || !MediaRecorder.isTypeSupported) return undefined;
  return RECORDING_TYPES.find((t) => MediaRecorder.isTypeSupported(t));
}

function extensionFor(mimeType: string): string {
  if (mimeType.includes('ogg')) return 'ogg';
  if (mimeType.includes('mp4') || mimeType.includes('aac')) return 'm4a';
  if (mimeType.includes('wav')) return 'wav';
  return 'webm';
}

const EMPTY_STATE: AudioRecorderState = {
  isRecording: false,
  audioUrl: null,
  audioBlob: null,
  audioFileName: null,
  source: null,
  duration: 0,
  error: null,
};

export function useAudioRecorder() {
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const urlRef = useRef<string | null>(null);

  const [state, setState] = useState<AudioRecorderState>(EMPTY_STATE);
  const [duration, setDuration] = useState(0);

  const stopTimer = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  };

  const replaceUrl = (blob: Blob | null) => {
    if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    urlRef.current = blob ? URL.createObjectURL(blob) : null;
    return urlRef.current;
  };

  // release the microphone and object URL when the component goes away
  useEffect(
    () => () => {
      stopTimer();
      streamRef.current?.getTracks().forEach((t) => t.stop());
      if (urlRef.current) URL.revokeObjectURL(urlRef.current);
    },
    [],
  );

  const startRecording = useCallback(async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        // keep the raw sound: noise suppression and auto gain remove breath sounds
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
      streamRef.current = stream;

      const mimeType = pickMimeType();
      const mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecorderRef.current = mediaRecorder;
      chunksRef.current = [];

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };

      mediaRecorder.onstop = () => {
        const type = mediaRecorder.mimeType || mimeType || 'audio/webm';
        const blob = new Blob(chunksRef.current, { type });
        setState((prev) => ({
          ...prev,
          audioUrl: replaceUrl(blob),
          audioBlob: blob,
          audioFileName: `recording.${extensionFor(type)}`,
          source: 'recording',
          isRecording: false,
        }));
        stream.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      };

      mediaRecorder.start();
      setDuration(0);
      stopTimer();
      timerRef.current = setInterval(() => setDuration((prev) => prev + 1), 1000);

      setState((prev) => ({ ...prev, isRecording: true, error: null }));
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to start recording';
      setState((prev) => ({ ...prev, error: `Microphone unavailable: ${message}` }));
    }
  }, []);

  const stopRecording = useCallback(() => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
      mediaRecorderRef.current.stop();
    }
    stopTimer();
  }, []);

  /** Use an existing audio file (e.g. a digital stethoscope recording) instead of the microphone */
  const loadFile = useCallback((file: File) => {
    if (!file.type.startsWith('audio/') && !/\.(wav|webm|ogg|m4a|mp3|flac)$/i.test(file.name)) {
      setState((prev) => ({ ...prev, error: 'Please choose an audio file (wav, webm, ogg, m4a, mp3 or flac).' }));
      return;
    }
    const url = replaceUrl(file);
    setDuration(0);
    setState({ ...EMPTY_STATE, audioUrl: url, audioBlob: file, audioFileName: file.name, source: 'upload' });

    const probe = new Audio();
    probe.preload = 'metadata';
    probe.onloadedmetadata = () => {
      if (Number.isFinite(probe.duration)) setDuration(Math.round(probe.duration));
    };
    probe.src = url ?? '';
  }, []);

  const clearRecording = useCallback(() => {
    stopTimer();
    replaceUrl(null);
    setState(EMPTY_STATE);
    setDuration(0);
  }, []);

  return {
    ...state,
    duration,
    startRecording,
    stopRecording,
    loadFile,
    clearRecording,
  };
}

export type AudioRecorderControls = ReturnType<typeof useAudioRecorder>;
