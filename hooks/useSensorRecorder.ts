// Sensor data collection hook
import { useRef, useState, useCallback } from 'react';

export interface SensorData {
  x: number[];
  y: number[];
  z: number[];
  timestamp: number;
}

export interface SensorRecorderState {
  isRecording: boolean;
  duration: number;
  sensorData: SensorData | null;
  error: string | null;
}

export function useSensorRecorder() {
  const [state, setState] = useState<SensorRecorderState>({
    isRecording: false,
    duration: 0,
    sensorData: null,
    error: null,
  });

  const [duration, setDuration] = useState(0);
  const timerRef = useRef<NodeJS.Timeout | null>(null);
  const dataRef = useRef<{ x: number[]; y: number[]; z: number[] }>({
    x: [],
    y: [],
    z: [],
  });

  const startRecording = useCallback(async () => {
    try {
      if (!('DeviceMotionEvent' in window)) {
        throw new Error('Device motion not supported on this device');
      }

      if (typeof DeviceMotionEvent !== 'undefined' && typeof (DeviceMotionEvent as any).requestPermission === 'function') {
        const permission = await (DeviceMotionEvent as any).requestPermission();
        if (permission !== 'granted') {
          throw new Error('Device motion permission denied');
        }
      }

      dataRef.current = { x: [], y: [], z: [] };
      setDuration(0);

      const handleMotion = (event: DeviceMotionEvent) => {
        if (event.acceleration) {
          dataRef.current.x.push(event.acceleration.x || 0);
          dataRef.current.y.push(event.acceleration.y || 0);
          dataRef.current.z.push(event.acceleration.z || 0);
        }
      };

      window.addEventListener('devicemotion', handleMotion);

      timerRef.current = setInterval(() => {
        setDuration((prev) => prev + 1);
      }, 1000);

      setState((prev) => ({
        ...prev,
        isRecording: true,
        error: null,
      }));

      (window as any).__sensorEventListener = handleMotion;
    } catch (error) {
      const message = error instanceof Error ? error.message : 'Failed to start sensor recording';
      setState((prev) => ({
        ...prev,
        error: message,
      }));
    }
  }, []);

  const stopRecording = useCallback(() => {
    if (state.isRecording) {
      window.removeEventListener('devicemotion', (window as any).__sensorEventListener);

      if (timerRef.current) {
        clearInterval(timerRef.current);
      }

      setState((prev) => ({
        ...prev,
        isRecording: false,
        duration,
        sensorData: {
          ...dataRef.current,
          timestamp: Date.now(),
        },
      }));
    }
  }, [state.isRecording, duration]);

  const clearRecording = useCallback(() => {
    setState({
      isRecording: false,
      duration: 0,
      sensorData: null,
      error: null,
    });
    setDuration(0);
  }, []);

  return {
    ...state,
    duration,
    startRecording,
    stopRecording,
    clearRecording,
  };
}

export type SensorRecorderControls = ReturnType<typeof useSensorRecorder>;
