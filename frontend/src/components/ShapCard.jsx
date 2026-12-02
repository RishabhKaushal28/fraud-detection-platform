import React, { useState } from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Cell
} from 'recharts';
import { SHAP_TOP_FEATURES } from '../data/realProjectData';

function CustomShapTooltip({ active, payload }) {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    return (
      <div className="glass-panel p-3 rounded-xl border border-purple-neon/40 shadow-glow-purple text-xs font-mono">
        <div className="flex items-center space-x-2 mb-1">
          <span className="font-bold text-sand-50 text-sm">{data.feature}</span>
          <span className="text-[10px] px-1.5 py-0.5 rounded bg-purple-neon/30 text-purple-bright">
            {data.share_pct.toFixed(1)}% Share
          </span>
        </div>
        <div className="text-sand-muted mb-1">{data.description}</div>
        <div className="text-purple-bright font-semibold">
          Mean |SHAP|: {data.mean_abs_shap.toFixed(4)}
        </div>
      </div>
    );
  }
  return null;
}

export default function ShapCard() {
  const [filterMode, setFilterMode] = useState('all');

  const chartData = filterMode === 'top5' 
    ? SHAP_TOP_FEATURES.slice(0, 5) 
    : SHAP_TOP_FEATURES;

  return (
    <div id="shap-graphs" className="glass-panel rounded-3xl p-6 border border-sand-200/15 flex flex-col justify-between">
      <div>
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-6">
          <div>
            <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
              <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
              <span>Module 3 • Explainable AI (SHAP)</span>
            </div>
            <h3 className="text-xl sm:text-2xl font-bold text-sand-50 tracking-tight">
              Why Does the AI Flag Fraud? (Feature Importance)
            </h3>
            <p className="text-xs text-sand-muted mt-1 max-w-xl">
              This chart shows which transaction features influence the model the most. The top 3 features (V14, V12, and V4) explain over 43% of the model's fraud decisions.
            </p>
          </div>

          <div className="flex items-center space-x-1.5 bg-forest-900/80 p-1 rounded-full border border-sand-200/10 self-start sm:self-center">
            <button
              onClick={() => setFilterMode('all')}
              className={`px-3 py-1 text-xs font-mono rounded-full transition-all ${
                filterMode === 'all'
                  ? 'bg-purple-neon text-white shadow-glow-purple'
                  : 'text-sand-muted hover:text-sand-200'
              }`}
            >
              All Top 10
            </button>
            <button
              onClick={() => setFilterMode('top5')}
              className={`px-3 py-1 text-xs font-mono rounded-full transition-all ${
                filterMode === 'top5'
                  ? 'bg-purple-neon text-white shadow-glow-purple'
                  : 'text-sand-muted hover:text-sand-200'
              }`}
            >
              Top 5 Drivers
            </button>
          </div>
        </div>

        {/* Recharts BarChart */}
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 10, right: 30, left: 30, bottom: 5 }}
            >
              <defs>
                {/* Electric Purple Gradient with Glowing End */}
                <linearGradient id="purpleBarGrad" x1="0" y1="0" x2="1" y2="0">
                  <stop offset="0%" stopColor="#6D28D9" stopOpacity={0.8} />
                  <stop offset="60%" stopColor="#885CF6" stopOpacity={0.95} />
                  <stop offset="100%" stopColor="#A78BFA" stopOpacity={1} />
                </linearGradient>
                <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
                  <feGaussianBlur stdDeviation="3" result="glow" />
                  <feComposite in="SourceGraphic" in2="glow" operator="over" />
                </filter>
              </defs>

              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#E8DCC4"
                opacity={0.08}
                horizontal={false}
              />

              <XAxis
                type="number"
                stroke="#E8DCC4"
                tick={{ fill: '#E8DCC4', fontSize: 11, fontFamily: 'monospace' }}
                domain={[0, 0.11]}
                tickFormatter={(val) => val.toFixed(2)}
              />

              <YAxis
                type="category"
                dataKey="feature"
                stroke="#E8DCC4"
                tick={{ fill: '#E8DCC4', fontSize: 12, fontWeight: 600, fontFamily: 'monospace' }}
                width={55}
              />

              <Tooltip
                content={<CustomShapTooltip />}
                cursor={{ fill: 'rgba(232, 220, 196, 0.05)' }}
              />

              <Bar
                dataKey="mean_abs_shap"
                fill="url(#purpleBarGrad)"
                radius={[0, 8, 8, 0]}
                barSize={16}
                filter="url(#glow)"
              >
                {chartData.map((entry, index) => (
                  <Cell
                    key={`cell-${index}`}
                    fill="url(#purpleBarGrad)"
                    className="hover:opacity-80 transition-opacity cursor-pointer"
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Footer Notes on SHAP Stability */}
      <div className="mt-4 pt-3 border-t border-sand-200/10 flex flex-wrap items-center justify-between text-[11px] font-mono text-sand-muted">
        <div>
          Stability Check: Explanations remain consistent (<span className="text-purple-bright font-bold">r = 0.998</span> rank correlation) across different data halves.
        </div>
        <div className="text-sand-300">
          Computed on 42,559 transactions
        </div>
      </div>
    </div>
  );
}
