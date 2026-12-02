import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend
} from 'recharts';
import { COST_STRATEGIES } from '../data/realProjectData';

function CustomCostTooltip({ active, payload, label }) {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    return (
      <div className="glass-panel p-3 rounded-xl border border-purple-neon/40 shadow-glow-purple text-xs font-mono">
        <div className="text-sand-50 font-bold mb-1">{data.strategy}</div>
        <div className="text-sand-muted">Flagged Txns: <span className="text-sand-100">{data.flagged}</span></div>
        <div className="text-sand-muted">Caught: <span className="text-emerald-400">{data.caught}</span> | Missed: <span className="text-red-400">{data.missed}</span></div>
        <div className="text-sand-200 mt-1">Total System Cost: <span className="text-sand-50 font-bold">${data.totalCost.toFixed(2)}</span></div>
        <div className="text-purple-bright font-bold mt-0.5">Capital Saved: ${data.savings.toFixed(2)}</div>
      </div>
    );
  }
  return null;
}

export default function CostStrategyCard() {
  return (
    <div className="glass-panel rounded-3xl p-6 border border-sand-200/15 flex flex-col justify-between">
      <div>
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
          <div>
            <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
              <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
              <span>Financial Impact & Cost Optimization</span>
            </div>
            <h3 className="text-xl sm:text-2xl font-bold text-sand-50 tracking-tight">
              Money Saved vs. Review Costs
            </h3>
            <p className="text-xs text-sand-muted mt-1 max-w-xl">
              Having a staff member review an alert costs money (assumed at $5.00 per review). Our cost rule only alerts if the expected money loss is bigger than the $5 review cost, saving over $9,680.
            </p>
          </div>
        </div>

        {/* Recharts BarChart */}
        <div className="h-64 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={COST_STRATEGIES}
              margin={{ top: 15, right: 20, left: 20, bottom: 25 }}
            >
              <defs>
                <linearGradient id="purpleCostGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#A78BFA" stopOpacity={1} />
                  <stop offset="100%" stopColor="#885CF6" stopOpacity={0.8} />
                </linearGradient>
                <linearGradient id="sandCostGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="#E8DCC4" stopOpacity={0.9} />
                  <stop offset="100%" stopColor="#BEA77B" stopOpacity={0.6} />
                </linearGradient>
              </defs>

              <CartesianGrid strokeDasharray="3 3" stroke="#E8DCC4" opacity={0.08} />

              <XAxis
                dataKey="strategy"
                stroke="#E8DCC4"
                tick={{ fill: '#E8DCC4', fontSize: 10, fontFamily: 'monospace' }}
                interval={0}
                angle={-15}
                textAnchor="end"
                height={45}
              />

              <YAxis
                stroke="#E8DCC4"
                tick={{ fill: '#E8DCC4', fontSize: 11, fontFamily: 'monospace' }}
                tickFormatter={(val) => `$${val}`}
              />

              <Tooltip content={<CustomCostTooltip />} />

              <Legend
                verticalAlign="top"
                align="right"
                wrapperStyle={{ paddingBottom: '8px', fontSize: '11px', fontFamily: 'monospace' }}
              />

              <Bar
                dataKey="savings"
                name="Capital Saved ($)"
                fill="url(#purpleCostGrad)"
                radius={[6, 6, 0, 0]}
              />

              <Bar
                dataKey="totalCost"
                name="Residual Net Cost ($)"
                fill="url(#sandCostGrad)"
                radius={[6, 6, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="mt-4 pt-3 border-t border-sand-200/10 flex items-center justify-between text-xs font-mono text-sand-muted">
        <div>
          Baseline Loss: <span className="text-red-400 font-bold">$10,637.21</span>
        </div>
        <div>
          Best Net Cost: <span className="text-emerald-400 font-bold">$945.78</span> (91.1% Cost Reduction)
        </div>
      </div>
    </div>
  );
}
