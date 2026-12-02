import React from 'react';

export default function Navbar({ activeTab, setActiveTab }) {
  const navItems = [
    { id: 'dashboard', label: 'Bento Dashboard' },
    { id: 'analyze', label: 'Single Txn Scanner' },
    { id: 'files', label: 'File Audit Scanner' },
    { id: 'shap', label: 'SHAP Explainability' },
    { id: 'calibration', label: 'Cost & Calibration' },
  ];

  return (
    <header className="sticky top-4 z-50 max-w-6xl mx-auto px-4 w-full">
      <nav className="glass-panel rounded-full px-5 py-3 flex items-center justify-between shadow-2xl border border-sand-200/15 backdrop-blur-xl">
        {/* Brand / Logo */}
        <div className="flex items-center space-x-3 cursor-pointer" onClick={() => setActiveTab('dashboard')}>
          <div className="w-8 h-8 rounded-full bg-purple-neon/20 border border-purple-neon/50 flex items-center justify-center text-purple-bright shadow-glow-purple">
            <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m5.618-4.016A11.955 11.955 0 0112 2.944a11.955 11.955 0 01-8.618 3.04A12.02 12.02 0 003 9c0 5.591 3.824 10.29 9 11.622 5.176-1.332 9-6.03 9-11.622 0-1.042-.133-2.052-.382-3.016z" />
            </svg>
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-bold tracking-tight text-sand-100 text-sm md:text-base">AEGIS<span className="text-purple-bright">GUARD</span></span>
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-forest-700/60 text-sand-300 font-mono border border-sand-200/20">v2.4-ML</span>
            </div>
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="hidden md:flex items-center space-x-1">
          {navItems.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`px-3 py-1.5 rounded-full text-xs font-medium transition-all duration-200 ${
                  isActive
                    ? 'bg-purple-neon text-white shadow-glow-purple'
                    : 'text-sand-muted hover:text-sand-100 hover:bg-sand-200/5'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>

        {/* Live Status Indicator */}
        <div className="flex items-center space-x-3">
          <div className="hidden sm:flex items-center space-x-2 text-xs font-mono text-sand-300 bg-forest-900/60 px-3 py-1 rounded-full border border-sand-200/10">
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
            <span>ExtraTrees • Isotonic</span>
          </div>
          <button
            onClick={() => setActiveTab('analyze')}
            className="text-xs px-3.5 py-1.5 rounded-full font-semibold bg-purple-neon text-white hover:bg-purple-bright shadow-glow-purple transition-all duration-200 flex items-center space-x-1.5"
          >
            <span>Scan Txn</span>
            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M14 5l7 7m0 0l-7 7m7-7H3" />
            </svg>
          </button>
        </div>
      </nav>
    </header>
  );
}
