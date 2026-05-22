import React, { useEffect, useState } from 'react'

function verdictClass(v) {
  if (!v) return 'verdict-nodata'
  const l = v.toLowerCase()
  if (l.includes('under')) return 'verdict-undervalued'
  if (l.includes('over'))  return 'verdict-overvalued'
  if (l.includes('fairly') || l.includes('fair')) return 'verdict-fairly'
  return 'verdict-mixed'
}

export default function Valuation({ onDeepDive }) {
  const [stocks, setStocks] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/valuations')
      .then(r => r.json())
      .then(data => { setStocks(data.valuations || []); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [])

  if (loading) return <div className="loading">Running valuations…</div>
  if (error)   return <div className="error-banner">Valuation error: {error}</div>

  return (
    <div>
      <h2 className="section-title">Valuation</h2>
      {stocks.length === 0
        ? <div className="empty">No holdings to value.</div>
        : (
          <div className="card-grid">
            {stocks.map(s => (
              <div key={s.symbol} className="card" onClick={() => onDeepDive(s.symbol)}>
                <div className="card-header">
                  <span className="card-symbol">{s.symbol}</span>
                  <span className={`verdict ${verdictClass(s.verdict)}`}>{s.verdict || 'No data'}</span>
                </div>
                <div className="card-name">{s.name}</div>

                <div className="card-row">
                  <span className="label">Price</span>
                  <span className="val">{s.price != null ? `$${s.price.toFixed(2)}` : '—'}</span>
                </div>
                <div className="card-row">
                  <span className="label">Graham IV</span>
                  <span className="val">{s.graham_iv != null ? `$${s.graham_iv.toFixed(2)}` : '—'}</span>
                </div>
                <div className="card-row">
                  <span className="label">Analyst Target</span>
                  <span className="val">{s.analyst_target != null ? `$${s.analyst_target.toFixed(2)}` : '—'}</span>
                </div>
                <div className="card-row">
                  <span className="label">P/E</span>
                  <span className="val">{s.pe != null ? s.pe.toFixed(1) : '—'}</span>
                </div>
                <div className="card-row">
                  <span className="label">EPS Growth</span>
                  <span className="val">{s.eps_growth != null ? `${(s.eps_growth * 100).toFixed(1)}%` : '—'}</span>
                </div>
              </div>
            ))}
          </div>
        )
      }
    </div>
  )
}
