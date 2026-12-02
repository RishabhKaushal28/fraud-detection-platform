import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { PRESET_TRANSACTIONS } from '../data/realProjectData';

export default function AnalyzeSection() {
  const [selectedPreset, setSelectedPreset] = useState(PRESET_TRANSACTIONS[0]);
  const [jsonText, setJsonText] = useState(JSON.stringify(PRESET_TRANSACTIONS[0].data, null, 2));
  const [isLoading, setIsLoading] = useState(false);
  const [analysisResult, setAnalysisResult] = useState(PRESET_TRANSACTIONS[0].simulated);
  const [parseError, setParseError] = useState(null);

  const handleSelectPreset = (preset) => {
    setSelectedPreset(preset);
    setJsonText(JSON.stringify(preset.data, null, 2));
    setParseError(null);
    setAnalysisResult(preset.simulated);
  };

  const handleAnalyze = async (e) => {
    e?.preventDefault();
    setParseError(null);
    setIsLoading(true);

    try {
      const parsedData = JSON.parse(jsonText);
      const amount = Number(parsedData.Amount ?? 0);

      try {
        const response = await fetch('/api/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(parsedData),
        });

        if (response.ok) {
          const apiData = await response.json();
          setAnalysisResult({
            raw_score: apiData.raw_score ?? 0.5,
            calibrated_probability: apiData.fraud_probability ?? 0.5,
            expected_loss: apiData.expected_loss ?? (apiData.fraud_probability ?? 0.5) * amount,
            review_cost: apiData.review_cost ?? 5.0,
            decision: apiData.action ?? (apiData.cost_decision ? 'REVIEW' : 'PASS'),
            confidence_status: apiData.confidence?.status ?? 'confident_fraud',
            conformal_set: apiData.confidence?.prediction_set ?? ['fraud'],
            action: apiData.action ?? 'REVIEW',
            top_drivers: apiData.shap_explanation?.top_features ?? selectedPreset.simulated.top_drivers,
          });
          setIsLoading(false);
          return;
        } else {
          const errData = await response.json().catch(() => null);
          const detail = typeof errData?.detail === 'string'
            ? errData.detail
            : Array.isArray(errData?.detail)
            ? errData.detail.map((d) => d.msg || `${d.loc?.slice(-1)[0]}: ${d.msg}`).join(', ')
            : `API Error (HTTP ${response.status}): ${response.statusText}`;
          setParseError(`Validation Error: ${detail}`);
          setIsLoading(false);
          return;
        }
      } catch (err) {
        setParseError('Backend service unreachable. Please ensure the AegisGuard API server is running on port 8008.');
        setIsLoading(false);
        return;
      }
    } catch (e) {
      setParseError('Invalid JSON format: please verify syntax.');
      setIsLoading(false);
    }
  };

  const prob = Number(analysisResult?.calibrated_probability ?? 0);
  const expLoss = Number(analysisResult?.expected_loss ?? 0);
  const confStatus = analysisResult?.confidence_status || 'confident_legit';

  let category = 'LEGIT';
  if (confStatus === 'confident_fraud' || prob >= 0.50) {
    category = 'FRAUD';
  } else if (confStatus === 'uncertain' || prob >= 0.05 || expLoss > 5.0) {
    category = 'UNCERTAIN';
  }

  const probPercent = (prob * 100).toFixed(1);
  const isReview = analysisResult?.action === 'REVIEW';

  // SVG Circular Gauge calculation
  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - ((analysisResult?.calibrated_probability ?? 0) * circumference);

  return (
    <div id="analyze" className="w-full max-w-6xl mx-auto px-4 py-8">
      {/* Section Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between mb-6">
        <div>
          <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright mb-1 uppercase tracking-wider">
            <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
            <span>Real-Time Transaction Scanner</span>
          </div>
          <h2 className="text-2xl sm:text-3xl font-bold text-sand-50 tracking-tight">
            Check Individual Transaction Risk
          </h2>
        </div>
        <p className="text-xs sm:text-sm text-sand-muted mt-2 md:mt-0 max-w-md">
          Test any payment transaction here. The AI calculates the calibrated fraud probability, checks if manual review is worth the $5 cost, and checks if it is confident or uncertain.
        </p>
      </div>

      {/* Preset Buttons */}
      <div className="mb-4">
        <label className="text-xs font-medium text-sand-300 block mb-2">
          Select Real-World Benchmark Scenario:
        </label>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-2">
          {PRESET_TRANSACTIONS.map((preset) => {
            const isSelected = selectedPreset.id === preset.id;
            return (
              <button
                key={preset.id}
                onClick={() => handleSelectPreset(preset)}
                className={`p-2.5 rounded-xl text-left transition-all border ${
                  isSelected
                    ? 'bg-purple-neon/15 border-purple-neon text-sand-50 shadow-glow-purple'
                    : 'bg-forest-900/60 border-sand-200/10 text-sand-muted hover:border-sand-200/30 hover:bg-forest-900'
                }`}
              >
                <div className="flex items-center justify-between text-[11px] mb-1">
                  <span className="font-mono text-purple-bright">{preset.badge}</span>
                  <span className="text-sand-400 font-mono">${preset.data.Amount.toFixed(2)}</span>
                </div>
                <div className="text-xs font-medium text-sand-100 truncate">{preset.label}</div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Bento-Grid Layout for Analyzer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: JSON Code Editor (7 cols) */}
        <div className="lg:col-span-7 glass-panel rounded-3xl p-5 border border-sand-200/15 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3 pb-3 border-b border-sand-200/10">
              <div className="flex items-center space-x-2">
                <div className="flex space-x-1.5">
                  <span className="w-2.5 h-2.5 rounded-full bg-red-500/70"></span>
                  <span className="w-2.5 h-2.5 rounded-full bg-yellow-500/70"></span>
                  <span className="w-2.5 h-2.5 rounded-full bg-emerald-500/70"></span>
                </div>
                <span className="text-xs font-mono text-sand-300 ml-2">transaction_payload.json</span>
              </div>
              <button
                onClick={() => setJsonText(JSON.stringify(selectedPreset.data, null, 2))}
                className="text-[11px] text-purple-bright hover:text-sand-100 transition font-mono"
              >
                Reset Defaults
              </button>
            </div>

            <div className="relative">
              <textarea
                value={jsonText}
                onChange={(e) => setJsonText(e.target.value)}
                rows={12}
                className="w-full bg-forest-950/80 rounded-xl p-3 text-xs font-mono text-sand-100 border border-sand-200/10 focus:border-purple-neon focus:outline-none focus:ring-1 focus:ring-purple-neon selection:bg-purple-neon/40 resize-none transition-all"
                placeholder='{"Time": 406.0, "Amount": 1845.50, "V1": -2.31, ...}'
              />
              {parseError && (
                <div className="mt-2 text-xs text-red-400 bg-red-950/40 border border-red-500/30 rounded-lg p-2 font-mono">
                  {parseError}
                </div>
              )}
            </div>
          </div>

          <div className="mt-4 flex items-center justify-between pt-3 border-t border-sand-200/10">
            <span className="text-[11px] text-sand-muted font-mono">
              Features: 30 inputs (Time, Amount, V1–V28)
            </span>
            <button
              onClick={handleAnalyze}
              disabled={isLoading}
              className="glass-button text-white font-semibold text-xs px-6 py-2.5 rounded-full flex items-center space-x-2 disabled:opacity-50"
            >
              {isLoading ? (
                <>
                  <svg className="animate-spin h-3.5 w-3.5 text-white" fill="none" viewBox="0 0 24 24">
                    <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                    <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                  </svg>
                  <span>Scoring Anomaly...</span>
                </>
              ) : (
                <>
                  <span>Run Deep Risk Assessment</span>
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14 5l7 7m0 0l-7 7m7-7H3" />
                  </svg>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Right Column: High-Impact Cinematic Verdict Bento Card (5 cols) */}
        <div className="lg:col-span-5 glass-panel rounded-3xl p-6 border border-sand-200/15 flex flex-col justify-between relative overflow-hidden">
          {/* Subtle electric purple corner glow */}
          <div className="absolute top-0 right-0 w-36 h-36 bg-purple-neon/20 rounded-full blur-3xl pointer-events-none"></div>

          <div>
            <div className="flex items-center justify-between mb-4">
              <span className="text-xs font-mono uppercase tracking-wider text-sand-300">
                Fraud Decision & Risk Status
              </span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-forest-900 border border-sand-200/20 text-purple-bright">
                ExtraTrees + SHAP Active
              </span>
            </div>

            {/* Circular Probability Gauge & Verdict Badge */}
            <div className="flex items-center justify-around py-4">
              {/* Circular Gauge */}
              <div className="relative flex items-center justify-center">
                <svg className="w-32 h-32 -rotate-90 transform">
                  {/* Background Track */}
                  <circle
                    cx="64"
                    cy="64"
                    r={radius}
                    stroke="currentColor"
                    strokeWidth="8"
                    className="text-forest-900/90"
                    fill="transparent"
                  />
                  {/* Glowing Animated Value Arc */}
                  <circle
                    cx="64"
                    cy="64"
                    r={radius}
                    stroke="#885CF6"
                    strokeWidth="8"
                    strokeDasharray={circumference}
                    strokeDashoffset={strokeDashoffset}
                    strokeLinecap="round"
                    className="transition-all duration-700 ease-out drop-shadow-[0_0_8px_rgba(136,92,246,0.8)]"
                    fill="transparent"
                  />
                </svg>
                <div className="absolute flex flex-col items-center">
                  <span className="text-2xl font-extrabold text-sand-50 font-mono">
                    {probPercent}%
                  </span>
                  <span className="text-[10px] font-mono text-sand-muted uppercase">P(Fraud)</span>
                </div>
              </div>

              {/* Decision Badge & 3-Way Risk Category */}
              <div className="flex flex-col items-start space-y-2">
                <span className="text-xs text-sand-muted font-mono">Detection Status:</span>
                <div
                  className={`px-4 py-2 rounded-2xl font-extrabold text-sm tracking-wide transition-all duration-300 flex items-center space-x-2 border ${
                    category === 'FRAUD'
                      ? 'bg-red-500/20 text-red-300 border-red-500/50 shadow-[0_0_20px_rgba(239,68,68,0.35)]'
                      : category === 'UNCERTAIN'
                      ? 'bg-purple-neon/20 text-purple-bright border-purple-neon/50 shadow-[0_0_20px_rgba(136,92,246,0.35)]'
                      : 'bg-emerald-500/20 text-emerald-300 border-emerald-500/50 shadow-[0_0_20px_rgba(16,185,129,0.35)]'
                  }`}
                >
                  <span className={`w-2.5 h-2.5 rounded-full ${category === 'FRAUD' ? 'bg-red-400 animate-ping' : category === 'UNCERTAIN' ? 'bg-purple-neon animate-pulse' : 'bg-emerald-400'}`}></span>
                  <span>{category === 'FRAUD' ? '🚨 FRAUD' : category === 'UNCERTAIN' ? '⚡ UNCERTAIN' : '✓ LEGIT'}</span>
                </div>
                <div className="flex items-center space-x-2 text-[11px] font-mono">
                  <span className="text-sand-muted">Action:</span>
                  <span className={`px-2 py-0.5 rounded font-bold ${isReview ? 'bg-red-950/60 text-red-300 border border-red-500/30' : 'bg-emerald-950/60 text-emerald-300 border border-emerald-500/30'}`}>
                    {analysisResult?.action}
                  </span>
                  <span className="text-sand-400">
                    ({isReview ? 'Review Required' : 'Auto-Approved'})
                  </span>
                </div>
              </div>
            </div>

            {/* Conformal Confidence Box */}
            <div className="mt-4 p-3 rounded-2xl bg-forest-900/70 border border-sand-200/15">
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="font-mono text-sand-300">Conformal Confidence:</span>
                <span className={`font-mono font-semibold uppercase text-xs ${
                  analysisResult?.confidence_status === 'confident_fraud' ? 'text-red-400' :
                  analysisResult?.confidence_status === 'confident_legit' ? 'text-emerald-400' : 'text-purple-bright'
                }`}>
                  {analysisResult?.confidence_status?.replace('_', ' ')}
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-sand-muted font-mono mt-1 pt-1 border-t border-sand-200/10">
                <span>Prediction Set:</span>
                <span className="text-sand-100 font-semibold">{`{ ${analysisResult?.conformal_set?.join(', ')} }`}</span>
              </div>
            </div>

            {/* Bayes Cost-Aware Formula Breakdown */}
            <div className="mt-3 p-3 rounded-2xl bg-forest-900/70 border border-sand-200/15 text-xs font-mono">
              <div className="flex items-center justify-between text-sand-muted">
                <span>Expected Loss:</span>
                <span className="text-sand-100 font-bold">${analysisResult?.expected_loss?.toFixed(2)}</span>
              </div>
              <div className="flex items-center justify-between text-sand-muted mt-1">
                <span>Manual Audit Cost:</span>
                <span className="text-sand-300 font-medium">${analysisResult?.review_cost?.toFixed(2)}</span>
              </div>
              <div className="mt-2 text-[10px] text-sand-400 leading-tight">
                Bayes minimum risk: flag when <span className="text-purple-bright">P(fraud) × Amount &gt; $5.00</span>
              </div>
            </div>

            {/* Local SHAP Drivers */}
            <div className="mt-3">
              <span className="text-[11px] font-mono text-sand-300 block mb-1.5">
                Top Local SHAP Feature Drivers:
              </span>
              <div className="space-y-1.5">
                {analysisResult?.top_drivers?.map((driver, idx) => (
                  <div key={idx} className="flex items-center justify-between text-[11px] p-1.5 rounded-lg bg-sand-200/5 font-mono">
                    <span className="text-sand-200">{driver.feature}</span>
                    <span className="text-purple-bright font-semibold">{driver.contribution}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
