import React from 'react';

export default function Footer() {
  return (
    <footer className="w-full max-w-6xl mx-auto px-4 py-12 mt-12 border-t border-sand-200/10 text-xs font-mono text-sand-muted flex flex-col sm:flex-row items-center justify-between gap-4">
      <div>
        <div className="text-sand-200 font-semibold text-sm">
          AI-Based Financial Fraud Detection and Risk Assessment Platform
        </div>
        <div className="text-sand-muted mt-0.5">
          B.Tech Major Project • School of Computer Science & Engineering, IILM University
        </div>
      </div>

      <div className="flex items-center space-x-4 text-sand-300">
        <span className="flex items-center space-x-1.5">
          <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
          <span>ULB Worldline Dataset (284k Txns)</span>
        </span>
        <span>•</span>
        <span className="text-purple-bright">SHAP + Calibration + Conformal</span>
      </div>
    </footer>
  );
}
