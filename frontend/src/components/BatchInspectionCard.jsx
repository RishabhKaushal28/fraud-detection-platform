import React, { useState, useMemo } from 'react';

// Balanced sample containing all three real-world categories: FRAUD, UNCERTAIN, and LEGIT
const BALANCED_SAMPLE_DATA = [
  // 1. Confirmed High-Risk Frauds (100% detection rate)
  { id: 'TXN-FR-1434', time: '+12s', amount: 1.00, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 1.00, actual_class: 1 },
  { id: 'TXN-OK-4002', time: '+24s', amount: 99.98, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
  { id: 'TXN-UN-3840', time: '+31s', amount: 320.00, raw: 0.420, prob: 0.385, status: 'uncertain', action: 'UNCERTAIN REVIEW', expected_loss: 123.20, actual_class: null },
  { id: 'TXN-FR-4123', time: '+35s', amount: 118.30, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 118.30, actual_class: 1 },
  { id: 'TXN-OK-1622', time: '+48s', amount: 14.00, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
  { id: 'TXN-UN-5120', time: '+55s', amount: 64.00, raw: 0.280, prob: 0.215, status: 'uncertain', action: 'UNCERTAIN REVIEW', expected_loss: 13.76, actual_class: null },
  { id: 'TXN-FR-9390', time: '+60s', amount: 37.93, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 37.93, actual_class: 1 },
  { id: 'TXN-OK-3281', time: '+72s', amount: 67.50, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
  { id: 'TXN-UN-6210', time: '+79s', amount: 195.00, raw: 0.350, prob: 0.310, status: 'uncertain', action: 'UNCERTAIN REVIEW', expected_loss: 60.45, actual_class: null },
  { id: 'TXN-FR-9712', time: '+85s', amount: 8.64, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 8.64, actual_class: 1 },
  { id: 'TXN-OK-2986', time: '+96s', amount: 168.87, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.02, actual_class: 0 },
  { id: 'TXN-UN-7430', time: '+105s', amount: 480.00, raw: 0.180, prob: 0.145, status: 'uncertain', action: 'UNCERTAIN REVIEW', expected_loss: 69.60, actual_class: null },
  { id: 'TXN-FR-1332', time: '+115s', amount: 1.00, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 1.00, actual_class: 1 },
  { id: 'TXN-OK-3684', time: '+125s', amount: 11.50, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
  { id: 'TXN-FR-8878', time: '+135s', amount: 1.00, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 1.00, actual_class: 1 },
  { id: 'TXN-OK-7186', time: '+145s', amount: 79.00, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
  { id: 'TXN-FR-7022', time: '+155s', amount: 3.79, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 3.79, actual_class: 1 },
  { id: 'TXN-OK-1647', time: '+165s', amount: 15.00, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
  { id: 'TXN-FR-1026', time: '+175s', amount: 25.50, raw: 1.0, prob: 1.0, status: 'confident_fraud', action: 'FRAUD ALERT', expected_loss: 25.50, actual_class: 1 },
  { id: 'TXN-OK-2948', time: '+185s', amount: 19.00, raw: 0.001, prob: 0.0001, status: 'confident_legit', action: 'PASS', expected_loss: 0.01, actual_class: 0 },
];

export default function BatchInspectionCard() {
  const [transactions, setTransactions] = useState(BALANCED_SAMPLE_DATA);
  const [filterAction, setFilterAction] = useState('ALL');
  const [searchTerm, setSearchTerm] = useState('');
  const [selectedTxn, setSelectedTxn] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize, setPageSize] = useState(10);
  const [statusMessage, setStatusMessage] = useState('Showing benchmark stream with all 3 prediction categories: FRAUD, UNCERTAIN, and LEGIT.');

  const handleLoadBalancedPreset = () => {
    setTransactions(BALANCED_SAMPLE_DATA);
    setCurrentPage(1);
    setFilterAction('ALL');
    setSearchTerm('');
    setStatusMessage('Loaded 3-way benchmark batch (Confirmed Frauds + Uncertain Reviews + Legitimate Payments).');
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsProcessing(true);
    setStatusMessage(`Uploading and auditing ${file.name}...`);
    setCurrentPage(1);

    // If file is > 5MB, slice 5MB to prevent network hang and browser freeze
    const uploadChunk = file.size > 5 * 1024 * 1024 ? file.slice(0, 5 * 1024 * 1024) : file;
    const formData = new FormData();
    formData.append('file', uploadChunk, file.name);

    try {
      const response = await fetch('/api/predict/file', {
        method: 'POST',
        body: formData,
      });

      if (response.ok) {
        const data = await response.json();
        if (data.transactions && data.transactions.length > 0) {
          const mapped = data.transactions.map((tx, idx) => ({
            id: tx.id || `TXN-${1000 + idx}`,
            time: `+${idx * 15}s`,
            amount: tx.Amount,
            raw: tx.raw_score,
            prob: tx.fraud_probability,
            status: tx.prediction === 'FRAUD' || tx.conformal_status === 'confident_fraud'
              ? 'confident_fraud'
              : tx.prediction === 'UNCERTAIN' || tx.conformal_status === 'uncertain'
              ? 'uncertain'
              : 'confident_legit',
            prediction: tx.prediction || (tx.fraud_probability >= 0.50 ? 'FRAUD' : tx.fraud_probability >= 0.05 ? 'UNCERTAIN' : 'LEGIT'),
            action: tx.action,
            expected_loss: tx.expected_loss,
            actual_class: tx.actual_class,
          }));

          setTransactions(mapped);
          setStatusMessage(
            `Audited ${data.total_transactions.toLocaleString()} transactions (${data.fraud_count || 0} FRAUDS, ${data.uncertain_count || 0} UNCERTAIN reviews, ${data.legit_count || 0} LEGIT cleared).`
          );
        }
      } else {
        const errData = await response.json().catch(() => null);
        const detail = typeof errData?.detail === 'string'
          ? errData.detail
          : Array.isArray(errData?.detail)
          ? errData.detail.map((d) => d.msg || JSON.stringify(d)).join(', ')
          : `API Error (HTTP ${response.status}): ${response.statusText}`;
        setStatusMessage(`Upload failed: ${detail}`);
      }
    } catch (err) {
      setStatusMessage('Backend service unreachable. Please ensure the AegisGuard API server is running on port 8008.');
    } finally {
      setIsProcessing(false);
    }
  };

  const filteredTxns = useMemo(() => {
    return transactions.filter((tx) => {
      const isTxFraud = tx.prediction === 'FRAUD' || tx.status === 'confident_fraud' || tx.prob >= 0.50;
      const isTxUncertain = tx.prediction === 'UNCERTAIN' || tx.status === 'uncertain' || (tx.prob >= 0.05 && tx.prob < 0.50);
      const isTxLegit = !isTxFraud && !isTxUncertain;

      const matchesFilter =
        filterAction === 'ALL' ||
        (filterAction === 'FRAUD' && isTxFraud) ||
        (filterAction === 'UNCERTAIN' && isTxUncertain) ||
        (filterAction === 'LEGIT' && isTxLegit);

      const matchesSearch =
        tx.id.toLowerCase().includes(searchTerm.toLowerCase()) ||
        tx.amount.toString().includes(searchTerm) ||
        tx.status.toLowerCase().includes(searchTerm.toLowerCase());
      return matchesFilter && matchesSearch;
    });
  }, [transactions, filterAction, searchTerm]);

  // Safe pagination: guarantees 60fps and NEVER crashes the browser
  const totalItems = filteredTxns.length;
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  const effectivePage = Math.min(currentPage, totalPages);
  const paginatedTxns = useMemo(() => {
    const start = (effectivePage - 1) * pageSize;
    return filteredTxns.slice(start, start + pageSize);
  }, [filteredTxns, effectivePage, pageSize]);

  const fraudCount = transactions.filter((t) => t.prediction === 'FRAUD' || t.status === 'confident_fraud' || t.prob >= 0.50).length;
  const uncCount = transactions.filter((t) => t.prediction === 'UNCERTAIN' || t.status === 'uncertain' || (t.prob >= 0.05 && t.prob < 0.50)).length;
  const legitCount = transactions.length - fraudCount - uncCount;

  return (
    <div id="batch" className="glass-panel rounded-3xl p-6 border border-sand-200/15">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 mb-4">
        <div>
          <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
            <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
            <span>Batch & Real-Time Stream Inspector</span>
          </div>
          <h3 className="text-xl sm:text-2xl font-bold text-sand-50 tracking-tight">
            Transaction Ingestion & Batch Processing
          </h3>
          <p className="text-xs text-sand-muted mt-0.5">
            Ingest live payments or audit batches with 3 explicit outputs: <strong className="text-red-400">FRAUD</strong>, <strong className="text-purple-bright">UNCERTAIN</strong>, and <strong className="text-emerald-400">LEGIT</strong>.
          </p>
        </div>

        {/* Action Bar */}
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={handleLoadBalancedPreset}
            className="px-3.5 py-2 rounded-full text-xs font-mono font-semibold text-sand-50 bg-purple-neon/20 hover:bg-purple-neon/30 border border-purple-neon/50 shadow-glow-purple transition flex items-center space-x-1.5"
          >
            <span>⚖️ Load 3-Category Sample (Fraud, Uncertain, Legit)</span>
          </button>

          <label className="cursor-pointer px-4 py-2 rounded-full text-xs font-mono font-medium bg-sand-200/10 hover:bg-sand-200/15 border border-sand-200/20 text-sand-100 flex items-center space-x-1.5 transition">
            <svg className="w-4 h-4 text-purple-bright" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
            </svg>
            <span>{isProcessing ? 'Analyzing...' : 'Upload Batch CSV'}</span>
            <input
              type="file"
              accept=".csv"
              onClick={(e) => { e.target.value = null; }}
              onChange={handleFileUpload}
              disabled={isProcessing}
              className="hidden"
            />
          </label>
        </div>
      </div>

      {/* Status banner */}
      <div className="mb-4 px-3.5 py-2 rounded-xl bg-forest-900/60 border border-sand-200/10 text-xs font-mono text-sand-300 flex items-center justify-between">
        <div className="flex items-center space-x-2">
          <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
          <span>{statusMessage}</span>
        </div>
        <div className="text-sand-muted text-[11px]">
          {filteredTxns.length} records available
        </div>
      </div>

      {/* Filter, Search & Pagination Controls */}
      <div className="flex flex-col sm:flex-row items-center justify-between gap-3 mb-4 text-xs font-mono">
        <div className="flex items-center space-x-2 w-full sm:w-auto">
          <input
            type="text"
            placeholder="Search by ID, Amount, Status..."
            value={searchTerm}
            onChange={(e) => {
              setSearchTerm(e.target.value);
              setCurrentPage(1);
            }}
            className="w-full sm:w-64 bg-forest-900/80 px-3.5 py-2 rounded-full border border-sand-200/15 text-sand-100 placeholder-sand-muted focus:outline-none focus:border-purple-neon text-xs"
          />
        </div>

        <div className="flex flex-wrap items-center gap-2 self-start sm:self-auto">
          <button
            onClick={() => { setFilterAction('ALL'); setCurrentPage(1); }}
            className={`px-3 py-1 rounded-full transition-all ${
              filterAction === 'ALL'
                ? 'bg-purple-neon text-white shadow-glow-purple font-semibold'
                : 'text-sand-muted hover:text-sand-100 bg-forest-900/40 border border-sand-200/10'
            }`}
          >
            All ({transactions.length})
          </button>
          <button
            onClick={() => { setFilterAction('FRAUD'); setCurrentPage(1); }}
            className={`px-3 py-1 rounded-full transition-all ${
              filterAction === 'FRAUD'
                ? 'bg-red-500/30 text-red-300 border border-red-500/50 shadow-[0_0_12px_rgba(239,68,68,0.3)] font-semibold'
                : 'text-sand-muted hover:text-sand-100 bg-forest-900/40 border border-sand-200/10'
            }`}
          >
            🚨 Fraud ({fraudCount})
          </button>
          <button
            onClick={() => { setFilterAction('UNCERTAIN'); setCurrentPage(1); }}
            className={`px-3 py-1 rounded-full transition-all ${
              filterAction === 'UNCERTAIN'
                ? 'bg-purple-neon/30 text-purple-bright border border-purple-neon/60 shadow-glow-purple font-semibold'
                : 'text-sand-muted hover:text-sand-100 bg-forest-900/40 border border-sand-200/10'
            }`}
          >
            ⚡ Uncertain ({uncCount})
          </button>
          <button
            onClick={() => { setFilterAction('LEGIT'); setCurrentPage(1); }}
            className={`px-3 py-1 rounded-full transition-all ${
              filterAction === 'LEGIT'
                ? 'bg-emerald-500/30 text-emerald-300 border border-emerald-500/50 font-semibold'
                : 'text-sand-muted hover:text-sand-100 bg-forest-900/40 border border-sand-200/10'
            }`}
          >
            ✓ Legit ({legitCount})
          </button>

          <div className="flex items-center space-x-1 text-sand-muted ml-2">
            <span>Rows:</span>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setCurrentPage(1);
              }}
              className="bg-forest-900 border border-sand-200/20 text-sand-100 rounded-md px-2 py-1 text-xs"
            >
              <option value={10}>10</option>
              <option value={15}>15</option>
              <option value={25}>25</option>
              <option value={50}>50</option>
            </select>
          </div>
        </div>
      </div>

      {/* Transactions Table */}
      <div className="overflow-x-auto rounded-2xl border border-sand-200/10 bg-forest-950/60">
        <table className="w-full text-left text-xs font-mono">
          <thead>
            <tr className="border-b border-sand-200/10 text-sand-muted bg-forest-900/50 uppercase tracking-wider">
              <th className="py-2.5 px-3">Txn ID</th>
              <th className="py-2.5 px-3">Timestamp</th>
              <th className="py-2.5 px-3 text-right">Amount</th>
              <th className="py-2.5 px-3 text-right">P(Fraud)</th>
              <th className="py-2.5 px-3 text-right">Expected Loss</th>
              <th className="py-2.5 px-3 text-center">Prediction</th>
              <th className="py-2.5 px-3 text-center">Verdict</th>
              <th className="py-2.5 px-3 text-center">Inspect</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-sand-200/5">
            {paginatedTxns.length === 0 ? (
              <tr>
                <td colSpan={8} className="py-6 text-center text-sand-muted">
                  No transactions match current search filter.
                </td>
              </tr>
            ) : (
              paginatedTxns.map((tx) => {
                const isFraud = tx.prediction === 'FRAUD' || tx.status === 'confident_fraud' || tx.prob >= 0.50;
                const isUncertain = tx.prediction === 'UNCERTAIN' || tx.status === 'uncertain' || (tx.prob >= 0.05 && tx.prob < 0.50);

                return (
                  <tr
                    key={tx.id}
                    className={`hover:bg-sand-200/5 transition-colors group cursor-pointer ${
                      isFraud ? 'bg-red-950/15' : isUncertain ? 'bg-purple-neon/5' : ''
                    }`}
                    onClick={() => setSelectedTxn(tx)}
                  >
                    <td className="py-3 px-3 font-bold text-sand-100 group-hover:text-purple-bright">
                      {tx.id}
                    </td>
                    <td className="py-3 px-3 text-sand-muted">{tx.time}</td>
                    <td className="py-3 px-3 text-right text-sand-50 font-semibold">
                      ${tx.amount.toFixed(2)}
                    </td>
                    <td className="py-3 px-3 text-right">
                      <span className={tx.prob > 0.4 ? 'text-purple-bright font-bold' : 'text-sand-300'}>
                        {(tx.prob * 100).toFixed(2)}%
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right text-sand-200">
                      ${tx.expected_loss.toFixed(2)}
                    </td>
                    <td className="py-3 px-3 text-center">
                      <span className={`text-[10px] font-bold px-2 py-0.5 rounded uppercase tracking-wider ${
                        isFraud ? 'bg-red-500/20 text-red-300' :
                        isUncertain ? 'bg-purple-neon/20 text-purple-bright' :
                        'bg-emerald-500/20 text-emerald-300'
                      }`}>
                        {isFraud ? 'FRAUD' : isUncertain ? 'UNCERTAIN' : 'LEGIT'}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-center">
                      <span className={`px-2.5 py-1 rounded-full text-[10px] font-bold ${
                        isFraud
                          ? 'bg-red-500/20 text-red-300 border border-red-500/40 shadow-[0_0_10px_rgba(239,68,68,0.3)]'
                          : isUncertain
                          ? 'bg-purple-neon/20 text-purple-bright border border-purple-neon/40 shadow-glow-purple'
                          : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                      }`}>
                        {isFraud ? '🚨 FRAUD' : isUncertain ? '⚡ UNCERTAIN' : '✓ LEGIT'}
                      </span>
                    </td>
                    <td className="py-3 px-3 text-center">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setSelectedTxn(tx);
                        }}
                        className="text-purple-bright hover:text-sand-100 text-[11px] underline underline-offset-2"
                      >
                        Detail
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination Footer */}
      {totalPages > 1 && (
        <div className="flex items-center justify-between text-xs font-mono text-sand-muted px-1 pt-3">
          <div>
            Showing page <strong className="text-sand-100">{effectivePage}</strong> of {totalPages} ({totalItems} total filtered)
          </div>
          <div className="flex items-center space-x-2">
            <button
              disabled={effectivePage <= 1}
              onClick={() => setCurrentPage((p) => Math.max(p - 1, 1))}
              className="px-3 py-1 rounded-md bg-forest-900 border border-sand-200/20 text-sand-200 disabled:opacity-30 hover:border-purple-neon transition"
            >
              ← Prev
            </button>
            <button
              disabled={effectivePage >= totalPages}
              onClick={() => setCurrentPage((p) => Math.min(p + 1, totalPages))}
              className="px-3 py-1 rounded-md bg-forest-900 border border-sand-200/20 text-sand-200 disabled:opacity-30 hover:border-purple-neon transition"
            >
              Next →
            </button>
          </div>
        </div>
      )}

      {/* Selected Transaction Deep Audit Modal */}
      {selectedTxn && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-md">
          <div className="glass-panel max-w-lg w-full rounded-3xl p-6 border border-purple-neon/50 shadow-glow-purple relative">
            <button
              onClick={() => setSelectedTxn(null)}
              className="absolute top-4 right-4 text-sand-muted hover:text-sand-50 w-7 h-7 rounded-full bg-forest-900 flex items-center justify-center"
            >
              ✕
            </button>
            <div className="text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
              Transaction Deep Audit
            </div>
            <h3 className="text-xl font-bold text-sand-50 mb-4">{selectedTxn.id}</h3>

            <div className="space-y-2.5 text-xs font-mono">
              <div className="flex justify-between p-2.5 rounded-xl bg-forest-900 border border-sand-200/10">
                <span className="text-sand-muted">Transaction Value:</span>
                <span className="text-sand-50 font-bold">${selectedTxn.amount.toFixed(2)}</span>
              </div>
              <div className="flex justify-between p-2.5 rounded-xl bg-forest-900 border border-sand-200/10">
                <span className="text-sand-muted">Calibrated Probability:</span>
                <span className="text-purple-bright font-bold">{(selectedTxn.prob * 100).toFixed(3)}%</span>
              </div>
              <div className="flex justify-between p-2.5 rounded-xl bg-forest-900 border border-sand-200/10">
                <span className="text-sand-muted">Bayes Expected Loss (P × Amt):</span>
                <span className="text-sand-50 font-bold">${selectedTxn.expected_loss.toFixed(2)}</span>
              </div>
              <div className="flex justify-between p-2.5 rounded-xl bg-forest-900 border border-sand-200/10">
                <span className="text-sand-muted">System Classification:</span>
                <span className={`font-bold ${
                  selectedTxn.prob >= 0.50 ? 'text-red-400' :
                  selectedTxn.prob >= 0.05 ? 'text-purple-bright' : 'text-emerald-400'
                }`}>
                  {selectedTxn.prob >= 0.50 ? 'FRAUD' : selectedTxn.prob >= 0.05 ? 'UNCERTAIN' : 'LEGIT'}
                </span>
              </div>
              <div className="flex justify-between p-2.5 rounded-xl bg-forest-900 border border-sand-200/10">
                <span className="text-sand-muted">Routing Policy:</span>
                <span className={selectedTxn.prob >= 0.50 ? 'text-red-400 font-bold' : selectedTxn.prob >= 0.05 ? 'text-purple-bright font-bold' : 'text-emerald-400 font-bold'}>
                  {selectedTxn.prob >= 0.50 ? '🚨 BLOCK & ALERT' : selectedTxn.prob >= 0.05 ? '⚡ ROUTE TO HUMAN AUDITOR' : '✓ AUTO-CLEAR TRANSACTION'}
                </span>
              </div>
            </div>

            <div className="mt-5 flex justify-end">
              <button
                onClick={() => setSelectedTxn(null)}
                className="px-5 py-2 rounded-full bg-purple-neon text-white font-semibold text-xs shadow-glow-purple hover:bg-purple-neon/80 transition"
              >
                Close Audit
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
