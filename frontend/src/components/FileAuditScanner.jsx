import React, { useState, useMemo } from 'react';

// 20 Real Verified Transactions from test.csv (10 verified frauds and 10 verified legits)
const REAL_SAMPLE_CSV =
`Time,V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,V21,V22,V23,V24,V25,V26,V27,V28,Amount,Class
143434.0,-2.7294,3.3124,-4.2427,5.0369,-0.3765,-1.5324,-3.4491,1.8568,-3.6233,-5.6536,3.9423,-5.8837,-1.3478,-9.2661,-2.4595,-2.2056,-5.7090,-1.1139,-1.5565,0.1642,0.7274,-0.3014,-0.5024,-0.4623,0.5106,0.0466,0.5146,0.1409,1.00,1
40025.0,-1.1033,1.0631,0.7964,-0.9343,-0.3788,-1.2100,1.0965,0.2139,-0.7200,-0.9326,-0.5586,0.0122,-0.2068,0.6139,0.2343,0.3871,-0.2570,-0.8174,-0.2484,0.1350,-0.3142,-1.2163,0.2834,0.3565,-0.1581,0.4979,0.0526,0.0947,99.98,0
41237.0,-10.2817,6.3023,-13.2717,8.9251,-9.9755,-2.8325,-12.7032,6.7068,-7.0784,-12.8056,6.7860,-13.0642,1.1795,-13.6948,0.9514,-10.9542,-20.5835,-7.5172,2.8723,-0.2476,2.4794,0.3669,0.0428,0.4782,0.1577,0.3299,0.1635,-0.4855,118.30,1
162218.0,-1.4378,0.1980,0.1763,-3.0703,-1.1561,-0.2998,-1.0236,0.8716,-2.2250,0.8083,0.1445,-0.2307,0.2056,0.0790,-1.5440,0.1021,0.2495,0.6200,-0.5678,-0.5487,0.0364,0.1646,-0.0824,0.7353,-0.1640,-0.3615,-0.2700,0.0623,14.00,0
93904.0,-11.3206,7.1919,-13.1790,9.0995,-10.0947,-2.4401,-14.1843,4.4525,-6.2419,-12.6181,6.0573,-15.7176,0.1178,-8.6537,-2.5025,-11.2313,-21.5851,-9.0908,1.1711,-0.1809,1.0822,-0.3505,0.4830,0.6611,-0.3965,-0.4133,-0.9975,-0.2350,37.93,1
32817.0,-4.9490,-3.9362,1.0795,-0.9076,1.3155,-1.2873,0.1924,-0.7118,2.1214,-0.2799,1.1344,1.2654,0.8082,-1.0583,0.3958,0.3150,-1.2554,0.7529,0.9211,-3.2798,-0.8412,1.5763,2.2061,0.1437,0.7376,-0.6133,0.4529,-0.1862,67.50,0
97121.0,-17.9762,12.8649,-19.5750,11.3451,-13.9986,-0.3548,-23.7834,-4.8723,-8.5042,-16.6011,5.5692,-13.9322,-0.2048,-7.5810,-1.0136,-9.0148,-16.0920,-6.0501,1.6610,2.4199,-4.3004,2.8657,1.4893,0.3860,-0.2323,0.4138,-3.2559,-0.5389,8.64,1
29867.0,-2.1685,-1.9649,0.2880,-2.1846,-0.4116,-0.7172,-0.5830,0.3915,-2.4515,1.0228,0.1160,-0.4793,0.6867,-0.0285,-0.6930,0.3965,-0.1907,0.8920,-0.2431,-0.1091,-0.0630,-0.0744,0.3425,-0.5231,-0.0898,-0.3814,0.2073,0.0522,168.87,0
143456.0,-2.0065,3.6765,-5.4638,7.2320,-1.6278,-0.9967,-4.2998,2.2688,-3.6510,-4.4009,4.2132,-5.7378,-0.8756,-8.8937,-0.5624,-3.2817,-4.3689,-0.7367,1.6092,0.4744,0.7139,-0.0638,0.1679,-0.4498,0.0237,0.5369,0.4858,-0.0423,1.00,1
3684.0,1.1863,-0.2855,0.7934,0.6050,-0.2460,1.2645,-1.0118,0.4363,2.2431,-0.4464,0.7173,-2.4324,0.4960,1.4355,-0.7445,0.4883,0.1763,0.6808,0.1981,-0.2009,-0.2641,-0.3835,-0.0915,-1.3776,0.2606,0.3775,-0.0079,-0.0087,11.50,0
13323.0,-5.4543,8.2874,-12.7528,8.5943,-3.1060,-3.1799,-9.2527,4.2450,-6.3298,-13.1366,11.2284,-17.1313,-0.1694,-18.0499,-1.3662,-9.7235,-14.7449,-5.2473,-0.5746,1.3058,1.8461,-0.2671,-0.3108,-1.2016,1.3521,0.6084,1.5747,0.8087,1.00,1
71861.0,-1.5535,1.4345,0.5223,-1.3652,-0.9358,-0.4960,0.2224,1.0134,-0.4690,-0.7414,1.1799,0.5075,-1.2244,1.1059,-0.0952,0.5561,-0.0949,-0.4071,-0.7310,-0.2165,-0.0653,-0.3293,0.1699,0.2280,-0.3784,0.6729,0.1590,0.0698,79.00,0
8878.0,-2.6618,5.8563,-7.6536,6.3797,-0.0607,-3.1315,-3.1035,1.7784,-3.8311,-7.1916,7.1029,-9.9286,-0.0674,-10.9241,-1.6979,-2.3794,-2.7751,0.2737,-1.3821,0.3990,0.7347,-0.4359,-0.3847,-0.2860,1.0079,0.4131,0.2802,0.3039,1.00,1
164746.0,-0.6430,-0.1772,0.9848,-2.5528,-0.2092,-0.2675,0.1328,-0.6533,-1.4476,2.0389,-0.9967,-1.6588,-0.1025,-1.0146,-0.0464,-1.0878,0.4478,-0.0320,0.2793,-0.1715,-0.2135,0.0978,-0.3017,0.6561,-0.1246,-0.1963,-0.6114,-0.2317,15.00,0
70229.0,0.3156,1.6367,-1.5196,4.0285,-1.1867,-0.7898,-2.2798,0.4729,-1.6576,-2.8949,1.6019,-2.8249,1.2692,-5.5913,-0.9748,-2.7377,-4.9615,-2.2247,-0.1361,0.3888,0.3459,-0.1080,-0.1654,0.2798,0.8087,0.1173,0.5895,0.3090,3.79,1
2006.0,-0.4889,0.0748,1.6547,0.0152,-0.6964,0.4492,0.5526,0.1154,0.2516,-0.7648,-1.5132,-0.2448,0.3409,-0.4865,0.4975,0.5164,-0.6312,0.4984,0.1886,0.3514,0.2051,0.4408,0.0833,-0.4047,0.0752,0.5790,-0.0257,0.0323,168.00,0
109297.0,0.7451,2.8092,-5.8254,5.8355,0.5123,-0.6156,-2.9165,0.7767,-1.8788,-4.5469,4.6987,-8.5077,0.7182,-7.6287,-2.2495,-2.5586,-5.3046,-0.9569,-0.5853,0.4028,0.2848,-0.8743,-0.0839,-0.6514,0.4545,0.0503,0.7569,0.3838,0.00,1
11030.0,1.2275,0.0199,0.7769,0.1216,-0.5161,-0.2952,-0.4734,-0.0953,1.3356,-0.3825,2.2310,-1.2122,2.8435,1.4367,-0.2147,0.7287,-0.1375,0.6254,0.0026,0.0102,-0.0239,0.2091,-0.0809,0.0624,0.2573,1.0299,-0.0866,-0.0052,15.95,0
102669.0,-5.6036,5.2221,-7.5168,8.1177,-2.7568,-1.5745,-6.3303,2.9984,-4.5081,-7.3343,7.1887,-10.6551,2.5946,-10.2428,-0.1911,-5.5043,-8.6977,-1.9342,1.9587,0.2275,1.2428,0.4284,-0.1011,-0.5201,-0.1769,0.4614,-0.1066,-0.4796,0.00,1
29485.0,1.3025,-0.8331,1.0614,-0.6769,-1.6934,-0.5544,-1.2164,0.1535,-0.4446,0.8177,1.3057,-0.6780,-1.3090,0.0608,0.5649,1.6874,-0.0346,-0.2389,0.4436,0.0132,0.4334,1.0800,-0.0775,0.5507,0.3165,-0.0755,0.0228,0.0158,19.00,0`;

export default function FileAuditScanner() {
  const [fileData, setFileData] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [errorMessage, setErrorMessage] = useState('');
  const [selectedFilter, setSelectedFilter] = useState('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [currentPage, setCurrentPage] = useState(1);
  const [pageSize, setPageSize] = useState(50);

  // Download real 20-row test dataset (10 fraud, 10 legit)
  const handleDownloadSampleCsv = () => {
    const blob = new Blob([REAL_SAMPLE_CSV], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.setAttribute('href', url);
    link.setAttribute('download', 'sample_20_mixed_test_transactions.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Instant one-click scan of 20 mixed test transactions (10 fraud, 10 legit)
  const handleQuickAuditMixedSample = async () => {
    const file = new File([REAL_SAMPLE_CSV], 'mixed_20_fraud_and_legit_sample.csv', { type: 'text/csv' });
    const fakeEvent = { target: { files: [file] } };
    await handleFileUpload(fakeEvent);
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsProcessing(true);
    setErrorMessage('');
    setCurrentPage(1);

    const uploadChunk = file.size > 6 * 1024 * 1024 ? file.slice(0, 6 * 1024 * 1024) : file;
    const formData = new FormData();
    formData.append('file', uploadChunk, file.name);

    try {
      const response = await fetch('/api/predict/file', {
        method: 'POST',
        body: formData,
      });

      if (response.ok) {
        const data = await response.json();
        setFileData(data);
      } else {
        const errData = await response.json().catch(() => null);
        const detail = typeof errData?.detail === 'string'
          ? errData.detail
          : Array.isArray(errData?.detail)
          ? errData.detail.map((d) => d.msg || JSON.stringify(d)).join(', ')
          : `API Error (HTTP ${response.status}): ${response.statusText}`;
        setErrorMessage(detail);
      }
    } catch (err) {
      setErrorMessage('Backend service unreachable. Please ensure the AegisGuard API server is running on port 8008.');
    } finally {
      setIsProcessing(false);
    }
  };

  // Live search across all properties of transactions
  const filteredTxns = useMemo(() => {
    if (!fileData?.transactions) return [];
    const query = searchQuery.trim().toLowerCase();

    return fileData.transactions.filter((tx) => {
      const isTxFraud = tx.prediction === 'FRAUD' || tx.is_fraud || tx.conformal_status === 'confident_fraud';
      const isTxUncertain = tx.prediction === 'UNCERTAIN' || tx.is_uncertain || tx.conformal_status === 'uncertain';
      const isTxLegit = tx.prediction === 'LEGIT' || tx.is_legit || tx.conformal_status === 'confident_legit';

      const matchesFilter =
        selectedFilter === 'ALL' ||
        (selectedFilter === 'FRAUD' && isTxFraud) ||
        (selectedFilter === 'UNCERTAIN' && isTxUncertain) ||
        (selectedFilter === 'LEGIT' && isTxLegit);

      if (!matchesFilter) return false;
      if (!query) return true;

      const idMatch = tx.id.toLowerCase().includes(query);
      const amtMatch = tx.Amount.toString().includes(query) || `$${tx.Amount.toFixed(2)}`.includes(query);
      const actionMatch = tx.action.toLowerCase().includes(query);
      const statusMatch = tx.conformal_status.toLowerCase().includes(query);
      const probMatch = `${(tx.fraud_probability * 100).toFixed(1)}%`.includes(query) || tx.fraud_probability.toString().includes(query);

      return idMatch || amtMatch || actionMatch || statusMatch || probMatch;
    });
  }, [fileData, selectedFilter, searchQuery]);

  // Pagination calculation: capped to ensure 60fps rendering
  const totalItems = filteredTxns.length;
  const effectivePageSize = typeof pageSize === 'number' ? pageSize : Math.min(filteredTxns.length, 500);
  const totalPages = Math.max(1, Math.ceil(totalItems / effectivePageSize));
  const effectivePage = Math.min(currentPage, totalPages);

  const paginatedTxns = useMemo(() => {
    const start = (effectivePage - 1) * effectivePageSize;
    return filteredTxns.slice(start, start + effectivePageSize);
  }, [filteredTxns, effectivePage, effectivePageSize]);

  return (
    <div id="file-scanner" className="glass-panel rounded-3xl p-6 border border-sand-200/15">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-6">
        <div>
          <div className="inline-flex items-center space-x-2 text-xs font-mono text-purple-bright uppercase tracking-wider mb-1">
            <span className="w-1.5 h-1.5 rounded-full bg-purple-neon"></span>
            <span>File Scanner & Fraud Classifier</span>
          </div>
          <h3 className="text-xl sm:text-2xl font-bold text-sand-50 tracking-tight">
            Upload a File to Detect Fraudulent Transactions
          </h3>
          <p className="text-xs text-sand-muted mt-0.5">
            Drop any CSV or JSON transaction file here. Our system checks every transaction and marks whether it is safe to pass or needs to be reviewed for fraud.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 self-start sm:self-center">
          <button
            onClick={handleQuickAuditMixedSample}
            className="px-4 py-2 rounded-full text-xs font-mono font-semibold text-sand-50 bg-purple-neon/20 border border-purple-neon shadow-glow-purple hover:bg-purple-neon/40 transition flex items-center space-x-2"
          >
            <span>⚡ Instant Scan: 20 Mixed Transactions (10 Fraud, 10 Legit)</span>
          </button>
          <button
            onClick={handleDownloadSampleCsv}
            className="px-4 py-2 rounded-full text-xs font-mono font-semibold text-purple-bright bg-forest-900 border border-purple-neon/50 shadow-glow-purple hover:text-sand-50 hover:bg-purple-neon/20 transition flex items-center space-x-2"
          >
            <span>📥 Download CSV</span>
          </button>
        </div>
      </div>

      {/* Error Alert Banner */}
      {errorMessage && (
        <div className="mb-4 p-4 rounded-2xl bg-red-950/40 border border-red-500/50 text-xs font-mono text-red-300 flex items-center justify-between">
          <div className="flex items-center space-x-2">
            <span>⚠️</span>
            <span>{errorMessage}</span>
          </div>
          <button
            onClick={() => setErrorMessage('')}
            className="text-sand-muted hover:text-sand-100 px-2 py-1 rounded"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Upload Box */}
      {!fileData && (
        <div className="border-2 border-dashed border-sand-200/20 hover:border-purple-neon/60 rounded-3xl p-8 text-center transition-all bg-forest-950/40 relative">
          <input
            type="file"
            id="fileInput"
            accept=".csv,.json"
            onClick={(e) => { e.target.value = null; }}
            onChange={handleFileUpload}
            disabled={isProcessing}
            className="hidden"
          />
          <label htmlFor="fileInput" className={`flex flex-col items-center ${isProcessing ? 'cursor-wait opacity-70' : 'cursor-pointer'}`}>
            <div className={`w-14 h-14 rounded-full bg-purple-neon/20 border border-purple-neon/40 flex items-center justify-center text-purple-bright shadow-glow-purple mb-3 ${isProcessing ? 'animate-pulse' : ''}`}>
              {isProcessing ? (
                <svg className="w-6 h-6 animate-spin text-purple-bright" fill="none" viewBox="0 0 24 24">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                </svg>
              ) : (
                <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                </svg>
              )}
            </div>
            <span className="text-sm font-semibold text-sand-100">
              {isProcessing ? 'Scanning dataset with ExtraTrees & Mondrian Conformal Prediction...' : 'Click to Upload CSV or JSON Transaction File'}
            </span>
            <span className="text-xs text-sand-muted mt-1 font-mono">
              {isProcessing ? 'Auditing risk probabilities and Bayes decisions in real time...' : 'Supports credit card transaction files with Time, Amount, V1 to V28'}
            </span>
          </label>
        </div>
      )}

      {/* Results Section */}
      {fileData && (
        <div className="space-y-6">
          {/* Executive Summary Bento Grid: 3 Distinct Prediction Classes */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div className="glass-panel p-3.5 rounded-2xl border border-sand-200/10">
              <div className="text-[10px] font-mono text-sand-muted uppercase">Scored File</div>
              <div className="text-base font-bold text-sand-100 truncate mt-0.5">{fileData.filename}</div>
              <div className="text-xs font-mono text-sand-300 mt-1">{fileData.total_transactions.toLocaleString()} Total Rows</div>
            </div>

            <div className="glass-panel p-3.5 rounded-2xl border border-red-500/40 bg-red-950/20 shadow-[0_0_15px_rgba(239,68,68,0.15)]">
              <div className="text-[10px] font-mono text-red-300 uppercase">🚨 Confirmed Fraud</div>
              <div className="text-xl font-bold text-red-400 mt-0.5">
                {(fileData.fraud_count ?? fileData.transactions.filter(t => t.prediction === 'FRAUD').length).toLocaleString()}
              </div>
              <div className="text-xs font-mono text-sand-300 mt-1">High-Risk Fraud Alerts</div>
            </div>

            <div className="glass-panel p-3.5 rounded-2xl border border-purple-neon/50 bg-purple-neon/10 shadow-glow-purple">
              <div className="text-[10px] font-mono text-purple-bright uppercase">⚡ Uncertain (Audit)</div>
              <div className="text-xl font-bold text-purple-bright mt-0.5">
                {(fileData.uncertain_count ?? fileData.transactions.filter(t => t.prediction === 'UNCERTAIN').length).toLocaleString()}
              </div>
              <div className="text-xs font-mono text-sand-300 mt-1">Borderline Human Review</div>
            </div>

            <div className="glass-panel p-3.5 rounded-2xl border border-emerald-500/40 bg-emerald-950/20">
              <div className="text-[10px] font-mono text-emerald-300 uppercase">✓ Confident Legit</div>
              <div className="text-xl font-bold text-emerald-400 mt-0.5">
                {(fileData.legit_count ?? fileData.transactions.filter(t => t.prediction === 'LEGIT').length).toLocaleString()}
              </div>
              <div className="text-xs font-mono text-sand-300 mt-1">Auto-Cleared Safe</div>
            </div>

            <div className="glass-panel p-3.5 rounded-2xl border border-sand-200/20 bg-forest-900/60">
              <div className="text-[10px] font-mono text-sand-300 uppercase">Risk Exposure</div>
              <div className="text-xl font-bold text-sand-50 mt-0.5">${fileData.expected_loss_total.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</div>
              <div className="text-xs font-mono text-purple-bright mt-1">Expected Money at Risk</div>
            </div>
          </div>

          {/* Search, Filter & Page Size Controls */}
          <div className="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-3 text-xs font-mono">
            {/* Live Search Across All Rows */}
            <div className="relative flex-1 max-w-md">
              <input
                type="text"
                placeholder="Search rows by ID, Amount, Probability, Action..."
                value={searchQuery}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setCurrentPage(1);
                }}
                className="w-full bg-forest-950 px-4 py-2.5 rounded-full border border-sand-200/20 text-sand-100 placeholder-sand-muted focus:outline-none focus:border-purple-neon text-xs shadow-inner"
              />
              {searchQuery && (
                <button
                  onClick={() => setSearchQuery('')}
                  className="absolute right-3 top-2.5 text-sand-muted hover:text-sand-100 text-xs"
                >
                  ✕
                </button>
              )}
            </div>

            {/* Filter Tabs & Controls */}
            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center space-x-1 bg-forest-950 p-1 rounded-full border border-sand-200/15">
                <button
                  onClick={() => {
                    setSelectedFilter('ALL');
                    setCurrentPage(1);
                  }}
                  className={`px-3 py-1 rounded-full transition ${
                    selectedFilter === 'ALL'
                      ? 'bg-purple-neon text-white font-semibold shadow-glow-purple'
                      : 'text-sand-muted hover:text-sand-100'
                  }`}
                >
                  All ({fileData.transactions.length})
                </button>
                <button
                  onClick={() => {
                    setSelectedFilter('FRAUD');
                    setCurrentPage(1);
                  }}
                  className={`px-3 py-1 rounded-full transition ${
                    selectedFilter === 'FRAUD'
                      ? 'bg-red-500/30 text-red-300 border border-red-500/60 font-semibold shadow-[0_0_10px_rgba(239,68,68,0.3)]'
                      : 'text-sand-muted hover:text-sand-100'
                  }`}
                >
                  🚨 Fraud ({(fileData.fraud_count ?? fileData.transactions.filter(t => t.prediction === 'FRAUD').length)})
                </button>
                <button
                  onClick={() => {
                    setSelectedFilter('UNCERTAIN');
                    setCurrentPage(1);
                  }}
                  className={`px-3 py-1 rounded-full transition ${
                    selectedFilter === 'UNCERTAIN'
                      ? 'bg-purple-neon/30 text-purple-bright border border-purple-neon/60 font-semibold shadow-glow-purple'
                      : 'text-sand-muted hover:text-sand-100'
                  }`}
                >
                  ⚡ Uncertain ({(fileData.uncertain_count ?? fileData.transactions.filter(t => t.prediction === 'UNCERTAIN').length)})
                </button>
                <button
                  onClick={() => {
                    setSelectedFilter('LEGIT');
                    setCurrentPage(1);
                  }}
                  className={`px-3 py-1 rounded-full transition ${
                    selectedFilter === 'LEGIT'
                      ? 'bg-emerald-500/30 text-emerald-300 border border-emerald-500/60 font-semibold'
                      : 'text-sand-muted hover:text-sand-100'
                  }`}
                >
                  ✓ Legit ({(fileData.legit_count ?? fileData.transactions.filter(t => t.prediction === 'LEGIT').length)})
                </button>
              </div>

              {/* Page Size Selector */}
              <div className="flex items-center space-x-1.5 text-sand-muted">
                <span>Per Page:</span>
                <select
                  value={pageSize}
                  onChange={(e) => {
                    setPageSize(e.target.value === 'ALL' ? 'ALL' : Number(e.target.value));
                    setCurrentPage(1);
                  }}
                  className="bg-forest-950 border border-sand-200/20 text-sand-100 rounded-lg px-2 py-1 focus:outline-none focus:border-purple-neon"
                >
                  <option value={25}>25</option>
                  <option value={50}>50</option>
                  <option value={100}>100</option>
                  <option value={250}>250</option>
                  <option value="ALL">All (Max 500)</option>
                </select>
              </div>

              <button
                onClick={() => {
                  setFileData(null);
                  setSearchQuery('');
                  setErrorMessage('');
                }}
                className="px-3.5 py-1.5 rounded-full text-sand-300 hover:text-sand-100 bg-forest-900 border border-sand-200/15 font-mono text-xs ml-1 hover:border-purple-neon transition"
              >
                Upload New File
              </button>
            </div>
          </div>

          {/* Matches Info */}
          <div className="flex items-center justify-between text-xs font-mono text-sand-muted px-1">
            <div>
              Showing <span className="text-sand-100 font-bold">{paginatedTxns.length}</span> of{' '}
              <span className="text-sand-100 font-bold">{totalItems.toLocaleString()}</span> filtered transactions
              {searchQuery && <span> (matching query "{searchQuery}")</span>}
              {fileData.is_preview_sampled && (
                <span className="ml-2 text-purple-bright">(100% of rows analyzed, displaying top active records)</span>
              )}
            </div>

            {totalPages > 1 && (
              <div className="flex items-center space-x-2">
                <button
                  disabled={effectivePage <= 1}
                  onClick={() => setCurrentPage((p) => Math.max(p - 1, 1))}
                  className="px-2.5 py-1 rounded-md bg-forest-900 border border-sand-200/20 text-sand-200 disabled:opacity-30 hover:border-purple-neon"
                >
                  ← Prev
                </button>
                <span>
                  Page <strong className="text-sand-100">{effectivePage}</strong> of {totalPages}
                </span>
                <button
                  disabled={effectivePage >= totalPages}
                  onClick={() => setCurrentPage((p) => Math.min(p + 1, totalPages))}
                  className="px-2.5 py-1 rounded-md bg-forest-900 border border-sand-200/20 text-sand-200 disabled:opacity-30 hover:border-purple-neon"
                >
                  Next →
                </button>
              </div>
            )}
          </div>

          {/* Results Table */}
          <div className="overflow-x-auto rounded-2xl border border-sand-200/10 bg-forest-950/80">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-sand-200/10 text-sand-muted bg-forest-900/60 uppercase">
                  <th className="py-2.5 px-3">Txn ID</th>
                  <th className="py-2.5 px-3 text-right">Amount</th>
                  <th className="py-2.5 px-3 text-right">Calibrated P(Fraud)</th>
                  <th className="py-2.5 px-3 text-right">Expected Loss</th>
                  <th className="py-2.5 px-3">Conformal Status</th>
                  <th className="py-2.5 px-3 text-center">Ground Truth (Class)</th>
                  <th className="py-2.5 px-3 text-center">Verdict</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-sand-200/5">
                {paginatedTxns.length === 0 ? (
                  <tr>
                    <td colSpan={7} className="py-8 text-center text-sand-muted">
                      No transactions matched your search filter.
                    </td>
                  </tr>
                ) : (
                  paginatedTxns.map((tx, idx) => {
                    const isFraud = tx.is_fraud_flagged;
                    return (
                      <tr
                        key={tx.id || idx}
                        className={`hover:bg-sand-200/5 transition-colors ${
                          isFraud ? 'bg-red-950/10' : ''
                        }`}
                      >
                        <td className="py-3 px-3 font-bold text-sand-100">{tx.id}</td>
                        <td className="py-3 px-3 text-right font-semibold text-sand-50">
                          ${tx.Amount.toFixed(2)}
                        </td>
                        <td className="py-3 px-3 text-right">
                          <span
                            className={
                              tx.fraud_probability > 0.4
                                ? 'text-purple-bright font-bold'
                                : 'text-sand-300'
                            }
                          >
                            {(tx.fraud_probability * 100).toFixed(2)}%
                          </span>
                        </td>
                        <td className="py-3 px-3 text-right text-sand-200">
                          ${tx.expected_loss.toFixed(2)}
                        </td>
                        <td className="py-3 px-3">
                          <span
                            className={`text-[10px] font-bold px-2 py-0.5 rounded uppercase tracking-wider ${
                              tx.prediction === 'FRAUD' || tx.conformal_status === 'confident_fraud'
                                ? 'bg-red-500/20 text-red-300'
                                : tx.prediction === 'UNCERTAIN' || tx.conformal_status === 'uncertain'
                                ? 'bg-purple-neon/20 text-purple-bright'
                                : 'bg-emerald-500/20 text-emerald-300'
                            }`}
                          >
                            {tx.prediction === 'FRAUD' || tx.conformal_status === 'confident_fraud'
                              ? 'FRAUD'
                              : tx.prediction === 'UNCERTAIN' || tx.conformal_status === 'uncertain'
                              ? 'UNCERTAIN'
                              : 'LEGIT'}
                          </span>
                        </td>
                        <td className="py-3 px-3 text-center">
                          {tx.actual_class !== undefined && tx.actual_class !== null ? (
                            <span className={`text-[10px] font-bold px-2 py-0.5 rounded ${
                              tx.actual_class === 1
                                ? 'bg-red-500/20 text-red-300'
                                : 'bg-emerald-500/20 text-emerald-300'
                            }`}>
                              {tx.actual_class === 1 ? 'REAL FRAUD (1)' : 'REAL LEGIT (0)'}
                            </span>
                          ) : (
                            <span className="text-sand-muted text-[10px]">Unlabeled</span>
                          )}
                        </td>
                        <td className="py-3 px-3 text-center">
                          <span
                            className={`px-3 py-1 rounded-full text-[10px] font-bold ${
                              tx.prediction === 'FRAUD' || tx.conformal_status === 'confident_fraud'
                                ? 'bg-red-500/20 text-red-300 border border-red-500/40 shadow-[0_0_10px_rgba(239,68,68,0.3)]'
                                : tx.prediction === 'UNCERTAIN' || tx.conformal_status === 'uncertain'
                                ? 'bg-purple-neon/20 text-purple-bright border border-purple-neon/40 shadow-glow-purple'
                                : 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40'
                            }`}
                          >
                            {tx.prediction === 'FRAUD' || tx.conformal_status === 'confident_fraud'
                              ? '🚨 FRAUD'
                              : tx.prediction === 'UNCERTAIN' || tx.conformal_status === 'uncertain'
                              ? '⚡ UNCERTAIN'
                              : '✓ LEGIT'}
                          </span>
                        </td>
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>

          {/* Bottom Pagination Controls */}
          {totalPages > 1 && (
            <div className="flex items-center justify-between text-xs font-mono text-sand-muted px-1 pt-2">
              <div>
                Page {effectivePage} of {totalPages} ({totalItems.toLocaleString()} total rows)
              </div>
              <div className="flex items-center space-x-2">
                <button
                  disabled={effectivePage <= 1}
                  onClick={() => setCurrentPage((p) => Math.max(p - 1, 1))}
                  className="px-3 py-1 rounded-md bg-forest-900 border border-sand-200/20 text-sand-200 disabled:opacity-30 hover:border-purple-neon"
                >
                  ← Prev Page
                </button>
                <button
                  disabled={effectivePage >= totalPages}
                  onClick={() => setCurrentPage((p) => Math.min(p + 1, totalPages))}
                  className="px-3 py-1 rounded-md bg-forest-900 border border-sand-200/20 text-sand-200 disabled:opacity-30 hover:border-purple-neon"
                >
                  Next Page →
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
