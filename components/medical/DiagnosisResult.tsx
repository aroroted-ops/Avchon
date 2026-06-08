'use client';

import React from 'react';
import { AlertCircle, CheckCircle, AlertTriangle, Zap } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { DiagnosisResponse } from '@/lib/api-client';
import { RESPIRATORY_CONDITIONS, CONFIDENCE_LEVELS } from '@/lib/config';

interface DiagnosisResultProps {
  result: DiagnosisResponse;
  loading?: boolean;
}

export function DiagnosisResult({ result, loading = false }: DiagnosisResultProps) {
  const conditionInfo = RESPIRATORY_CONDITIONS[result.prediction as keyof typeof RESPIRATORY_CONDITIONS];
  const confidence = result.confidence;
  const confidenceLevel =
    confidence >= CONFIDENCE_LEVELS.high.min
      ? 'high'
      : confidence >= CONFIDENCE_LEVELS.medium.min
        ? 'medium'
        : 'low';

  const getSeverityColor = (severity: string) => {
    switch (severity) {
      case 'critical':
        return 'bg-red-100 text-red-800 border-red-300 dark:bg-red-900/30 dark:text-red-300 dark:border-red-700';
      case 'high':
        return 'bg-orange-100 text-orange-800 border-orange-300 dark:bg-orange-900/30 dark:text-orange-300 dark:border-orange-700';
      case 'medium':
        return 'bg-yellow-100 text-yellow-800 border-yellow-300 dark:bg-yellow-900/30 dark:text-yellow-300 dark:border-yellow-700';
      default:
        return 'bg-green-100 text-green-800 border-green-300 dark:bg-green-900/30 dark:text-green-300 dark:border-green-700';
    }
  };

  const getSeverityIcon = (severity: string) => {
    switch (severity) {
      case 'critical':
        return <Zap className="h-5 w-5" />;
      case 'high':
        return <AlertTriangle className="h-5 w-5" />;
      case 'medium':
        return <AlertCircle className="h-5 w-5" />;
      default:
        return <CheckCircle className="h-5 w-5" />;
    }
  };

  if (loading) {
    return (
      <Card className="animate-pulse space-y-4 p-6">
        <div className="h-8 w-3/4 rounded bg-gray-200 dark:bg-gray-700" />
        <div className="h-4 w-1/2 rounded bg-gray-200 dark:bg-gray-700" />
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <Card className={`border-l-4 p-6 ${getSeverityColor(conditionInfo?.severity || 'low')}`}>
        <div className="flex items-start gap-4">
          <div className="text-3xl">{conditionInfo?.icon || '❓'}</div>
          <div className="flex-1">
            <h2 className="text-2xl font-bold">{conditionInfo?.name || 'Unknown'}</h2>
            <p className="text-sm opacity-75">{conditionInfo?.description}</p>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <Card className="p-4">
          <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">Overall Confidence</div>
          <div className="mt-2 flex items-end gap-2">
            <div className="text-3xl font-bold">{(confidence * 100).toFixed(1)}%</div>
            <div className={`rounded px-2 py-1 text-xs font-semibold ${CONFIDENCE_LEVELS[confidenceLevel].color} text-white`}>
              {CONFIDENCE_LEVELS[confidenceLevel].label}
            </div>
          </div>
          <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-gray-200 dark:bg-gray-700">
            <div
              className={`h-full transition-all ${CONFIDENCE_LEVELS[confidenceLevel].color}`}
              style={{ width: `${confidence * 100}%` }}
            />
          </div>
        </Card>

        {result.scores.audio !== null && (
          <Card className="p-4">
            <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">Audio Score</div>
            <div className="mt-2 text-2xl font-bold text-blue-600">{(result.scores.audio * 100).toFixed(1)}%</div>
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-gray-200 dark:bg-gray-700">
              <div
                className="h-full bg-blue-600 transition-all"
                style={{ width: `${result.scores.audio * 100}%` }}
              />
            </div>
          </Card>
        )}

        {result.scores.video !== null && (
          <Card className="p-4">
            <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">Video Score</div>
            <div className="mt-2 text-2xl font-bold text-green-600">{(result.scores.video * 100).toFixed(1)}%</div>
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-gray-200 dark:bg-gray-700">
              <div
                className="h-full bg-green-600 transition-all"
                style={{ width: `${result.scores.video * 100}%` }}
              />
            </div>
          </Card>
        )}

        {result.scores.sensor !== null && (
          <Card className="p-4">
            <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">Sensor Score</div>
            <div className="mt-2 text-2xl font-bold text-purple-600">{(result.scores.sensor * 100).toFixed(1)}%</div>
            <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-gray-200 dark:bg-gray-700">
              <div
                className="h-full bg-purple-600 transition-all"
                style={{ width: `${result.scores.sensor * 100}%` }}
              />
            </div>
          </Card>
        )}
      </div>

      {conditionInfo?.severity !== 'low' && (
        <Card className="border-l-4 border-orange-400 bg-orange-50 p-4 dark:border-orange-600 dark:bg-orange-900/20">
          <div className="flex gap-3">
            <AlertTriangle className="h-5 w-5 flex-shrink-0 text-orange-600 dark:text-orange-400" />
            <div>
              <h3 className="font-semibold text-orange-900 dark:text-orange-300">Medical Attention Recommended</h3>
              <p className="text-sm text-orange-800 dark:text-orange-400">
                Please consult with a healthcare professional for proper diagnosis and treatment.
              </p>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}
