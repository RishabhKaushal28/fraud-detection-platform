import React, { useState } from 'react';
import { MODEL_ZOO_COMPARISON } from '../data/realProjectData';

export default function ModelZooLeaderboard() {
  const [filter, setFilter] = useState('ALL');

  const filteredModels = filter === 'ALL'
    ? MODEL_ZOO_COMPARISON
    : MODEL_ZOO_COMPARISON.filter((m) => m.family.toUpperCase().includes(filter));

  return (
    <div className="glass-panel rounded-3xl p-6 border border-sand-200/15">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-5">
        <div>
          <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
            <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
            <span>Module 2 • Comparison of 15 Machine Learning Models</span>
          </div>
          <h3 className="text-xl sm:text-2xl font-bold text-sand-50 tracking-tight">
            Model Comparison Leaderboard
          </h3>
          <p className="text-xs text-sand-muted mt-0.5">
            We trained 15 models and tested them on 42,559 transactions. Extra Trees caught the most fraud with the fewest false alarms, achieving the highest PR-AUC score (0.8552).
          </p>
        </div>

        {/* Filter Pills */}
        <div className="flex items-center space-x-1.5 bg-forest-900/80 p-1 rounded-full border border-sand-200/10 self-start sm:self-center text-xs font-mono">
          {['ALL', 'BAGGING', 'BOOSTING', 'LINEAR'].map((f) => (
            <button
              key={f}
              onClick={() => setFilter(f)}
              className={`px-3 py-1 rounded-full transition-all ${
                filter === f
                  ? 'bg-purple-neon text-white shadow-glow-purple font-semibold'
                  : 'text-sand-muted hover:text-sand-100'
              }`}
            >
              {f}
            </button>
          ))}
        </div>
      </div>

      {/* Styled Glass Table */}
      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs font-mono">
          <thead>
            <tr className="border-b border-sand-200/10 text-sand-muted uppercase tracking-wider">
              <th className="py-2.5 px-3">Rank</th>
              <th className="py-2.5 px-3">Model Name</th>
              <th className="py-2.5 px-3">Family</th>
              <th className="py-2.5 px-3 text-right">PR-AUC</th>
              <th className="py-2.5 px-3 text-right">ROC-AUC</th>
              <th className="py-2.5 px-3 text-right">F1 Score</th>
              <th className="py-2.5 px-3 text-right">Recall</th>
              <th className="py-2.5 px-3 text-right">Precision</th>
              <th className="py-2.5 px-3 text-right">Training Time</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-sand-200/5">
            {filteredModels.map((m) => {
              const isBest = m.rank === 1;
              return (
                <tr
                  key={m.name}
                  className={`transition-colors ${
                    isBest
                      ? 'bg-purple-neon/10 hover:bg-purple-neon/15 font-semibold text-sand-50'
                      : 'hover:bg-sand-200/5 text-sand-200'
                  }`}
                >
                  <td className="py-3 px-3">
                    {isBest ? (
                      <span className="inline-flex items-center justify-center w-5 h-5 rounded-full bg-purple-neon text-white text-[10px] shadow-glow-purple">
                        1
                      </span>
                    ) : (
                      <span className="text-sand-400">#{m.rank}</span>
                    )}
                  </td>
                  <td className="py-3 px-3">
                    <div className="flex items-center space-x-2">
                      <span className={isBest ? 'text-purple-bright font-bold' : 'text-sand-100'}>
                        {m.name}
                      </span>
                      {isBest && (
                        <span className="text-[9px] px-1.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                          Selected Champion
                        </span>
                      )}
                    </div>
                  </td>
                  <td className="py-3 px-3 text-sand-muted">{m.family}</td>
                  <td className="py-3 px-3 text-right font-bold text-sand-50">
                    <span className={isBest ? 'text-purple-bright' : ''}>
                      {m.prAuc.toFixed(4)}
                    </span>
                  </td>
                  <td className="py-3 px-3 text-right text-sand-300">{m.rocAuc.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right text-sand-200">{m.f1.toFixed(4)}</td>
                  <td className="py-3 px-3 text-right text-sand-300">{(m.recall * 100).toFixed(1)}%</td>
                  <td className="py-3 px-3 text-right text-sand-300">{(m.precision * 100).toFixed(1)}%</td>
                  <td className="py-3 px-3 text-right text-sand-muted">{m.time.toFixed(1)}s</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
