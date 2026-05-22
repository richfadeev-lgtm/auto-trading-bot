import React, { useEffect, useState } from 'react'

function Stat({ label, value }) {
  return (
    <div className="stat-item">
      <div className="stat-label">{label}</div>
      <div className="stat-val">{value ?? '—'}</div>
    </div>
  )
}

export default function DeepDive({ symbol, onClose }) {
  const [data, setData]     = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError]   = useState(null)

  useEffect(() => {
    if (!symbol) return
    setLoading(true)
    setData(null)
    setError(null)
    fetch(`/api/deepdive/${symbol}`)
      .then(r => r.json())
      .then(d => { setData(d); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [symbol])

  function fmt(n, prefix = '$', decimals = 2) {
    if (n == null) return '—'
    return prefix + Number(n).toFixed(decimals)
  }
  function fmtPct(n) {
    if (n == null) return '—'
    return (n >= 0 ? '+' : '') + (n * 100).toFixed(2) + '%'
  }
  function fmtB(n) {
    if (n == null) return '—'
    if (Math.abs(n) >= 1e9) return '$' + (n / 1e9).toFixed(1) + 'B'
    if (Math.abs(n) >= 1e6) return '$' + (n / 1e6).toFixed(1) + 'M'
    return '$' + n.toFixed(0)
  }

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal" onClick={e => e.stopPropagation()}>
        <button className="modal-close" onClick={onClose}>×</button>

        {loading && <div className="loading">Loading {symbol}…</div>}
        {error   && <div className="error-banner">Error: {error}</div>}

        {data && (
          <>
            <h2>{symbol}</h2>
            <div className="modal-sub">{data.name}</div>

            <div className="stat-grid">
              <Stat label="Price"          value={fmt(data.price)} />
              <Stat label="Change (1d)"    value={
                data.change_pct != null
                  ? <span className={data.change_pct >= 0 ? 'pos' : 'neg'}>{fmtPct(data.change_pct)}</span>
                  : '—'
              } />
              <Stat label="52w High"       value={fmt(data.high_52w)} />
              <Stat label="52w Low"        value={fmt(data.low_52w)} />
              <Stat label="Market Cap"     value={fmtB(data.market_cap)} />
              <Stat label="P/E Ratio"      value={data.pe != null ? data.pe.toFixed(1) : '—'} />
              <Stat label="EPS"            value={fmt(data.eps)} />
              <Stat label="EPS Growth"     value={fmtPct(data.eps_growth)} />
              <Stat label="Graham IV"      value={fmt(data.graham_iv)} />
              <Stat label="Analyst Target" value={fmt(data.analyst_target)} />
              <Stat label="Div Yield"      value={data.div_yield != null ? (data.div_yield * 100).toFixed(2) + '%' : '—'} />
              <Stat label="Beta"           value={data.beta != null ? data.beta.toFixed(2) : '—'} />
            </div>

            {data.summary && (
              <div className="modal-summary">{data.summary}</div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
