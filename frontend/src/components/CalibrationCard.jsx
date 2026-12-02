import React from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';
import { CALIBRATION_CURVES, CALIBRATION_METRICS } from '../data/realProjectData';

function CustomCalibrationTooltip({ active, payload, label }) {
  if (active && payload && payload.length) {
    return (
      <div className="glass-panel p-3 rounded-xl border border-purple-neon/40 shadow-glow-purple text-xs font-mono">
        <div className="text-sand-100 font-semibold mb-1">Bin Midpoint: {label}</div>
        {payload.map((item, idx) => (
          <div key={idx} className="flex items-center justify-between space-x-3 my-0.5">
            <span style={{ color: item.color }} className="font-medium">
              {item.name}:
            </span>
            <span className="text-sand-50 font-bold">
              {typeof item.value === 'number' ? item.value.toFixed(4) : item.value}
            </span>
          </div>
        ))}
      </div>
    );
  }
  return null;
}

export default function CalibrationCard() {
  return (
    <div id="calibration" className="glass-panel rounded-3xl p-6 border border-sand-200/15 flex flex-col justify-between">
      <div>
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
          <div>
            <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
              <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
              <span>Module 4 • Probability Calibration</span>
            </div>
            <h3 className="text-xl sm:text-2xl font-bold text-sand-50 tracking-tight">
              Honest Fraud Probabilities (Calibration Curve)
            </h3>
            <p className="text-xs text-sand-muted mt-1 max-w-xl">
              Standard AI models are often falsely overconfident. We used Isotonic Regression to turn raw scores into real, trustworthy probabilities so a 20% prediction actually means 20% real fraud.
            </p>
          </div>
          <span className="px-3 py-1 rounded-full bg-forest-900 border border-sand-200/20 text-xs font-mono text-emerald-400 self-start sm:self-center">
            Isotonic Selected
          </span>
        </div>

        {/* Recharts LineChart */}
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={CALIBRATION_CURVES}
              margin={{ top: 15, right: 30, left: 10, bottom: 5 }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
                stroke="#E8DCC4"
                opacity={0.08}
              />

              <XAxis
                dataKey="bin"
                stroke="#E8DCC4"
                tick={{ fill: '#E8DCC4', fontSize: 11, fontFamily: 'monospace' }}
                tickFormatter={(val) => val.toFixed(2)}
                label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -2, fill: '#E8DCC4', fontSize: 10 }}
              />

              <YAxis
                stroke="#E8DCC4"
                tick={{ fill: '#E8DCC4', fontSize: 11, fontFamily: 'monospace' }}
                domain={[0, 1]}
                tickFormatter={(val) => val.toFixed(1)}
                label={{ value: 'Empirical Fraud Rate', angle: -90, position: 'insideLeft', fill: '#E8DCC4', fontSize: 10 }}
              />

              <Tooltip content={<CustomCalibrationTooltip />} />

              <Legend
                verticalAlign="top"
                align="right"
                wrapperStyle={{ paddingBottom: '8px', fontSize: '11px', fontFamily: 'monospace' }}
              />

              {/* Perfectly Calibrated Diagonal Line */}
              <Line
                type="monotone"
                dataKey="perfect"
                name="Perfect Diagonal"
                stroke="#E8DCC4"
                strokeWidth={1.5}
                strokeDasharray="4 4"
                dot={false}
                opacity={0.5}
              />

              {/* Uncalibrated Raw Score */}
              <Line
                type="monotone"
                dataKey="uncalibrated"
                name="Raw ExtraTrees"
                stroke="#94A3B8"
                strokeWidth={1.5}
                dot={{ r: 3, fill: '#94A3B8' }}
                opacity={0.6}
              />

              {/* Platt Scaling */}
              <Line
                type="monotone"
                dataKey="platt"
                name="Platt (Sigmoid)"
                stroke="#D8C7A5"
                strokeWidth={1.8}
                dot={{ r: 3, fill: '#D8C7A5' }}
              />

              {/* Isotonic Curve - Electric Purple Glowing Highlight */}
              <Line
                type="monotone"
                dataKey="isotonic"
                name="Isotonic Regression (Chosen)"
                stroke="#885CF6"
                strokeWidth={3}
                dot={{ r: 4, fill: '#885CF6', stroke: '#E8DCC4', strokeWidth: 1.5 }}
                activeDot={{ r: 6, fill: '#A78BFA', stroke: '#885CF6', strokeWidth: 2 }}
                filter="drop-shadow(0 0 6px rgba(136, 92, 246, 0.7))"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Calibration Comparison Table Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 mt-4 pt-3 border-t border-sand-200/10">
        {CALIBRATION_METRICS.map((metric, idx) => (
          <div
            key={idx}
            className={`p-2.5 rounded-xl border text-xs font-mono transition-all ${
              metric.method.includes('Isotonic')
                ? 'bg-purple-neon/15 border-purple-neon text-sand-50 shadow-glow-purple'
                : 'bg-forest-900/40 border-sand-200/10 text-sand-muted'
            }`}
          >
            <div className="flex items-center justify-between mb-1">
              <span className="font-bold text-sand-200 truncate">{metric.method}</span>
              <span className="text-[10px] text-purple-bright">{metric.status}</span>
            </div>
            <div className="flex items-center justify-between text-[11px]">
              <span>Brier Score:</span>
              <span className="text-sand-100 font-bold">{metric.brier.toFixed(6)}</span>
            </div>
            <div className="flex items-center justify-between text-[11px] mt-0.5">
              <span>Log Loss:</span>
              <span className="text-sand-300">{metric.logLoss.toFixed(5)}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
