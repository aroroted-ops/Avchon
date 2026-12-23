'use client';

import React from 'react';
import { AlertCircle, CheckCircle, AlertTriangle, Zap, Info, FlaskConical } from 'lucide-react';
import { Card } from '@/components/ui/card';
import { DiagnosisResponse, AdventitiousFinding } from '@/lib/api-client';
import { CONFIDENCE_LEVELS, COUGH_TYPES, getConditionInfo, type Severity } from '@/lib/config';

interface DiagnosisResultProps {
  result: DiagnosisResponse;
  loading?: boolean;
}

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

function confidenceLevel(confidence: number) {
  return confidence >= CONFIDENCE_LEVELS.high.min ? 'high' : confidence >= CONFIDENCE_LEVELS.medium.min ? 'medium' : 'low';
}

function getSeverityColor(severity: Severity | string) {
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
}

function SeverityIcon({ severity }: { severity: Severity | string }) {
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
}

function Bar({ value, color }: { value: number; color: string }) {
  return (
    <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-gray-200 dark:bg-gray-700">
      <div className={`h-full transition-all ${color}`} style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }} />
    </div>
  );
}

function AdventitiousCard({ title, finding }: { title: string; finding: AdventitiousFinding }) {
  const likely = finding.max_probability >= 0.5;
  return (
    <Card className="p-4">
      <div className="flex items-center justify-between">
        <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">{title}</div>
        <span
          className={`rounded px-2 py-0.5 text-xs font-semibold ${
            likely
              ? 'bg-orange-100 text-orange-800 dark:bg-orange-900/30 dark:text-orange-300'
              : 'bg-gray-100 text-gray-700 dark:bg-gray-800 dark:text-gray-300'
          }`}
        >
          {likely ? 'Possibly present' : 'Not detected'}
        </span>
      </div>
      <div className="mt-2 text-2xl font-bold">{pct(finding.max_probability)}</div>
      <div className="text-xs text-gray-500 dark:text-gray-400">
        highest probability · present in {pct(finding.fraction_of_recording)} of the recording
      </div>
      <Bar value={finding.max_probability} color={likely ? 'bg-orange-500' : 'bg-gray-400'} />
    </Card>
  );
}

export function DiagnosisResult({ result, loading = false }: DiagnosisResultProps) {
  if (loading) {
    return (
      <Card className="animate-pulse space-y-4 p-6">
        <div className="h-8 w-3/4 rounded bg-gray-200 dark:bg-gray-700" />
        <div className="h-4 w-1/2 rounded bg-gray-200 dark:bg-gray-700" />
      </Card>
    );
  }

  const findings = result.findings ?? {};
  const cough = findings.cough_type;
  const coughInfo = cough ? COUGH_TYPES[cough.type] : undefined;
  const conditionInfo = getConditionInfo(result.prediction);
  const confidence = result.confidence ?? 0;
  const level = confidenceLevel(confidence);
  const classScores = Object.entries(result.class_scores ?? {}).sort((a, b) => b[1] - a[1]);
  const modalityScores = (['audio', 'video', 'sensor'] as const).filter((m) => result.scores?.[m] != null);
  const skipped = result.modalities_skipped ?? [];
  const severity = conditionInfo?.severity ?? 'low';

  return (
    <div className="space-y-6">
      {result.mock && (
        <Card className="border-l-4 border-red-400 bg-red-50 p-4 dark:border-red-600 dark:bg-red-900/20">
          <div className="flex gap-3">
            <AlertTriangle className="h-5 w-5 flex-shrink-0 text-red-600 dark:text-red-400" />
            <div className="text-sm text-red-800 dark:text-red-300">
              <span className="font-semibold">Placeholder result.</span> No trained model was available for the inputs
              you sent, so these numbers are random. Add audio to get a real analysis.
            </div>
          </div>
        </Card>
      )}

      {/* main result: a condition, or the cough type for a cough-only request */}
      {result.prediction ? (
        <Card className={`border-l-4 p-6 ${getSeverityColor(severity)}`}>
          <div className="flex items-start gap-4">
            <div className="text-3xl">{conditionInfo?.icon || '❓'}</div>
            <div className="flex-1">
              <div className="flex items-center gap-2">
                <h2 className="text-2xl font-bold">{conditionInfo?.name || result.prediction}</h2>
                <SeverityIcon severity={severity} />
              </div>
              <p className="text-sm opacity-75">{conditionInfo?.description}</p>
              {conditionInfo?.includes && (
                <p className="mt-1 text-xs opacity-75">Covers: {conditionInfo.includes.join(', ')}</p>
              )}
            </div>
          </div>
        </Card>
      ) : cough ? (
        <Card className="border-l-4 border-blue-300 bg-blue-50 p-6 text-blue-900 dark:border-blue-700 dark:bg-blue-900/20 dark:text-blue-200">
          <div className="flex items-start gap-4">
            <div className="text-3xl">{coughInfo?.icon || '🗣️'}</div>
            <div className="flex-1">
              <h2 className="text-2xl font-bold">{coughInfo?.name || cough.type}</h2>
              <p className="text-sm opacity-75">{coughInfo?.description}</p>
            </div>
          </div>
        </Card>
      ) : (
        <Card className="p-6">
          <h2 className="text-xl font-semibold">No result</h2>
          <p className="text-sm text-gray-600 dark:text-gray-400">The server returned no prediction for these inputs.</p>
        </Card>
      )}

      {/* scores */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        {result.prediction && result.confidence != null && (
          <Card className="p-4">
            <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">Overall Confidence</div>
            <div className="mt-2 flex items-end gap-2">
              <div className="text-3xl font-bold">{pct(confidence)}</div>
              <div className={`rounded px-2 py-1 text-xs font-semibold ${CONFIDENCE_LEVELS[level].color} text-white`}>
                {CONFIDENCE_LEVELS[level].label}
              </div>
            </div>
            <Bar value={confidence} color={CONFIDENCE_LEVELS[level].color} />
          </Card>
        )}

        {cough && (
          <Card className="p-4">
            <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">Cough Type</div>
            <div className="mt-2 text-2xl font-bold">{coughInfo?.name || cough.type}</div>
            <div className="text-xs text-gray-500 dark:text-gray-400">
              {pct(cough.confidence)} confidence
              {cough.coughs_detected != null && ` · ${cough.coughs_detected} cough${cough.coughs_detected === 1 ? '' : 's'} detected`}
            </div>
            {cough.wet_probability != null && (
              <>
                <div className="mt-2 flex justify-between text-xs text-gray-500 dark:text-gray-400">
                  <span>dry</span>
                  <span>wet {pct(cough.wet_probability)}</span>
                </div>
                <Bar value={cough.wet_probability} color="bg-blue-500" />
              </>
            )}
            {cough.mock && <div className="mt-2 text-xs text-red-600">Placeholder: cough model not loaded</div>}
          </Card>
        )}

        {modalityScores.map((m) => (
          <Card key={m} className="p-4">
            <div className="text-sm font-semibold capitalize text-gray-600 dark:text-gray-400">{m} Score</div>
            <div className="mt-2 text-2xl font-bold text-blue-600">{pct(result.scores[m] as number)}</div>
            <Bar value={result.scores[m] as number} color="bg-blue-600" />
          </Card>
        ))}
      </div>

      {classScores.length > 0 && (
        <Card className="p-4">
          <div className="text-sm font-semibold text-gray-600 dark:text-gray-400">All classes</div>
          <div className="mt-3 space-y-3">
            {classScores.map(([key, value]) => (
              <div key={key}>
                <div className="flex justify-between text-sm">
                  <span>{getConditionInfo(key)?.name || key}</span>
                  <span className="font-mono">{pct(value)}</span>
                </div>
                <Bar value={value} color={key === result.prediction ? 'bg-blue-600' : 'bg-gray-400'} />
              </div>
            ))}
          </div>
        </Card>
      )}

      {(findings.crackles || findings.wheezes) && (
        <div className="space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-gray-700 dark:text-gray-300">
            <FlaskConical className="h-4 w-4" />
            Lung sound findings (experimental)
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {findings.crackles && <AdventitiousCard title="Crackles" finding={findings.crackles} />}
            {findings.wheezes && <AdventitiousCard title="Wheezes" finding={findings.wheezes} />}
          </div>
          <p className="text-xs text-gray-500 dark:text-gray-400">
            The detector was trained on children&apos;s stethoscope recordings and is unreliable on other devices. Treat
            this as a hint, not a finding.
          </p>
        </div>
      )}

      {skipped.length > 0 && (
        <div className="flex gap-2 text-sm text-gray-600 dark:text-gray-400">
          <Info className="mt-0.5 h-4 w-4 flex-shrink-0" />
          <span>
            Not used in this result: {skipped.join(', ')} (no model trained on real data yet).
          </span>
        </div>
      )}

      {result.prediction && severity !== 'low' && (
        <Card className="border-l-4 border-orange-400 bg-orange-50 p-4 dark:border-orange-600 dark:bg-orange-900/20">
          <div className="flex gap-3">
            <AlertTriangle className="h-5 w-5 flex-shrink-0 text-orange-600 dark:text-orange-400" />
            <div>
              <h3 className="font-semibold text-orange-900 dark:text-orange-300">Medical Attention Recommended</h3>
              <p className="text-sm text-orange-800 dark:text-orange-400">
                Please consult a healthcare professional for proper diagnosis and treatment.
              </p>
            </div>
          </div>
        </Card>
      )}

      <Card className="bg-gray-50 p-4 dark:bg-gray-900">
        <p className="text-xs text-gray-600 dark:text-gray-400">
          Research software, not a medical device. The models were trained on public stethoscope and phone recordings
          and are often wrong on new devices and people. Never use this result to make or skip a medical decision.
        </p>
      </Card>
    </div>
  );
}
