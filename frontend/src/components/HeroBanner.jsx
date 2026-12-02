import React, { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { MODEL_META } from '../data/realProjectData';

export default function HeroBanner({ onQuickStart }) {
  const [meta, setMeta] = useState(MODEL_META);

  useEffect(() => {
    fetch('/api/metrics')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) {
          setMeta((prev) => ({
            ...prev,
            prAuc: data.pr_auc ?? prev.prAuc,
            rocAuc: data.roc_auc ?? prev.rocAuc,
            precision: data.precision ?? prev.precision,
            recall: data.recall ?? prev.recall,
            f1: data.f1 ?? prev.f1,
            totalSavingsVsNoSystem: data.policy_b_deployed?.net_savings ?? prev.totalSavingsVsNoSystem,
          }));
        }
      })
      .catch(() => {});
  }, []);

  return (
    <section className="relative pt-8 pb-4 text-center max-w-5xl mx-auto px-4 overflow-hidden">
      {/* Ambient background glow orb */}
      <div className="ambient-glow top-0 left-1/2 -translate-x-1/2 -translate-y-1/3"></div>

      <motion.div
        initial={{ opacity: 0, y: 15 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6 }}
        className="inline-flex items-center space-x-2 px-4 py-1.5 rounded-full bg-forest-900/80 border border-sand-200/20 text-xs text-sand-200 mb-6 backdrop-blur-md shadow-inner-glow"
      >
        <span className="w-2 h-2 rounded-full bg-purple-neon shadow-[0_0_8px_#885CF6]"></span>
        <span className="font-mono text-sand-300">Phase II major project</span>
        <span className="text-sand-muted">•</span>
        <span className="text-purple-bright font-medium">B.Tech CSE Implementation</span>
      </motion.div>

      <motion.h1
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, delay: 0.1 }}
        className="text-3xl sm:text-4xl md:text-5xl font-extrabold tracking-tight text-sand-50 leading-[1.2]"
      >
        AI-Based Financial Fraud Detection <br />
        <span className="bg-gradient-to-r from-sand-100 via-sand-200 to-purple-bright bg-clip-text text-transparent">
          and Risk Assessment Platform
        </span>
      </motion.h1>

      <motion.p
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, delay: 0.2 }}
        className="mt-4 text-sm sm:text-base text-sand-muted max-w-2xl mx-auto leading-relaxed"
      >
        We built a fraud detector that <span className="text-sand-100 font-medium">explains its decisions</span> (SHAP),
        is <span className="text-sand-100 font-medium">aware of review costs</span> (Bayes Minimum Risk), and is{' '}
        <span className="text-purple-bright font-medium">honest about its confidence</span> by routing uncertain cases to human experts (Conformal Prediction).
      </motion.p>

      {/* Action Bar */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.7, delay: 0.3 }}
        className="mt-6 flex flex-wrap items-center justify-center gap-3"
      >
        <button
          onClick={onQuickStart}
          className="glass-button text-white text-xs sm:text-sm font-semibold px-6 py-2.5 rounded-full flex items-center space-x-2 shadow-glow-purple"
        >
          <span>Check a Transaction</span>
          <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 10V3L4 14h7v7l9-11h-7z" />
          </svg>
        </button>
        <a
          href="#shap-graphs"
          className="px-5 py-2.5 rounded-full text-xs sm:text-sm font-medium text-sand-200 bg-sand-200/5 hover:bg-sand-200/10 border border-sand-200/15 backdrop-blur-md transition-all"
        >
          View Charts & Explanations ↓
        </a>
      </motion.div>

      {/* 4 Cinematic Stat Pills */}
      <motion.div
        initial={{ opacity: 0, y: 25 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.4 }}
        className="grid grid-cols-2 md:grid-cols-4 gap-3 mt-10"
      >
        <div className="glass-panel rounded-2xl p-4 text-left border border-sand-200/10 hover:border-purple-neon/40 transition-all">
          <div className="flex items-center justify-between">
            <div className="text-[11px] font-mono text-sand-muted uppercase tracking-wider">Top Performing Model</div>
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-purple-neon/20 text-purple-bright border border-purple-neon/40">test split</span>
          </div>
          <div className="text-lg font-bold text-sand-100 mt-1">{meta.bestModel}</div>
          <div className="text-xs text-sand-300 font-mono mt-0.5">PR-AUC score: {meta.prAuc.toFixed(4)}</div>
        </div>

        <div className="glass-panel rounded-2xl p-4 text-left border border-sand-200/10 hover:border-purple-neon/40 transition-all">
          <div className="flex items-center justify-between">
            <div className="text-[11px] font-mono text-sand-muted uppercase tracking-wider">Probability Calibration</div>
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-purple-neon/20 text-purple-bright border border-purple-neon/40">test split</span>
          </div>
          <div className="text-lg font-bold text-sand-100 mt-1">{meta.calibrationMethod}</div>
          <div className="text-xs text-purple-bright font-mono mt-0.5">Fixes overconfident scores</div>
        </div>

        <div className="glass-panel rounded-2xl p-4 text-left border border-sand-200/10 hover:border-purple-neon/40 transition-all">
          <div className="flex items-center justify-between">
            <div className="text-[11px] font-mono text-sand-muted uppercase tracking-wider">Decision Rule</div>
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-purple-neon/20 text-purple-bright border border-purple-neon/40">test split</span>
          </div>
          <div className="text-lg font-bold text-sand-100 mt-1">Cost-Aware Rule</div>
          <div className="text-xs text-sand-300 font-mono mt-0.5">Flag if risk loss &gt; $5 review cost</div>
        </div>

        <div className="glass-panel rounded-2xl p-4 text-left border border-sand-200/10 hover:border-purple-neon/40 transition-all">
          <div className="flex items-center justify-between">
            <div className="text-[11px] font-mono text-sand-muted uppercase tracking-wider">Money Saved</div>
            <span className="text-[9px] font-mono px-1.5 py-0.5 rounded bg-purple-neon/20 text-purple-bright border border-purple-neon/40">test split</span>
          </div>
          <div className="text-lg font-bold text-emerald-400 mt-1">${meta.totalSavingsVsNoSystem.toLocaleString()}</div>
          <div className="text-xs text-sand-300 font-mono mt-0.5">Deployed Policy (Bayes + Conformal)</div>
        </div>
      </motion.div>
    </section>
  );
}
