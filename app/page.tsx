'use client'

import { DiagnosticSystem } from '@/components/medical'
import { AlertCircle, Shield } from 'lucide-react'

export default function DiagnosticPage() {
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100 dark:from-slate-950 dark:to-slate-900">
      <header className="sticky top-0 z-50 border-b border-gray-200 bg-white/80 backdrop-blur-md dark:border-gray-800 dark:bg-gray-900/80">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-blue-600">
              <span className="text-lg font-bold text-white">🫁</span>
            </div>
            <div>
              <h1 className="font-bold text-gray-900 dark:text-white">RespiAI</h1>
              <p className="text-xs text-gray-600 dark:text-gray-400">Respiratory Diagnostics</p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-sm text-gray-600 dark:text-gray-400">
            <Shield className="h-4 w-4" />
            <span className="hidden sm:inline">Educational Use Only</span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4">
        <DiagnosticSystem />
      </main>

      <footer className="border-t border-gray-200 bg-white py-6 dark:border-gray-800 dark:bg-gray-900">
        <div className="mx-auto max-w-7xl px-4 text-center text-sm text-gray-600 dark:text-gray-400">
          <p className="flex items-center justify-center gap-2">
            <AlertCircle className="h-4 w-4" />
            This tool is for educational purposes only and does not provide medical diagnosis.
          </p>
          <p className="mt-2">
            Always consult a qualified healthcare professional for medical advice.
          </p>
        </div>
      </footer>
    </div>
  )
}
