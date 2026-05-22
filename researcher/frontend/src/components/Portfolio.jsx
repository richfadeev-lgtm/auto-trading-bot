import React, { useEffect, useState } from 'react'

export default function Portfolio({ onDeepDive }) {
  const [positions, setPositions] = useState([])
  const [loading, setLoading]     = useState(true)
  const [error, setError]         = useState(null)

  useEffect(() => {
    fetch('/api/positions')
      .then(r => r.json())
      .then(data => { setPositions(data.positions || []); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [])

  const totalPnl = positions.reduce((s, p) => s + (p.unrealized_pl || 0), 0)

  if (loading) return <div className="loading">Loading positions…</div>
  if (error)   return <div className="error-banner">Portfolio error: {error}</div>

  return (
    <div>
      <h2 className="section-title">
        Portfolio
        {positions.length > 0 && (
          <span style={{ float: 'right', fontSize: 13, fontFamily: 'var(--mono)' }}>
            Unrealized P&amp;L:&nbsp;
            <span className={totalPnl >= 0 ? 'pos' : 'neg'}>
              {totalPnl >= 0 ? '+' : ''}{totalPnl.toFixed(2)}
            </span>
          </span>
        )}
      </h2>

      {positions.length === 0
        ? <div className="empty">No open positions.</div>
        : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Symbol</th>
                  <th>Qty</th>
                  <th>Avg Entry</th>
                  <th>Current</th>
                  <th>Mkt Value</th>
                  <th>Unr. P&amp;L</th>
                  <th>P&amp;L %</th>
                </tr>
              </thead>
              <tbody>
                {positions.map(p => {
                  const pct = p.unrealized_plpc != null ? p.unrealized_plpc * 100 : null
                  const cls = (v) => v == null ? '' : v >= 0 ? 'pos' : 'neg'
                  return (
                    <tr key={p.symbol} onClick={() => onDeepDive(p.symbol)}>
                      <td className="td-symbol">{p.symbol}</td>
                      <td>{p.qty}</td>
                      <td>{p.avg_entry_price != null ? `$${p.avg_entry_price.toFixed(2)}` : '—'}</td>
                      <td>{p.current_price  != null ? `$${p.current_price.toFixed(2)}`  : '—'}</td>
                      <td>{p.market_value   != null ? `$${p.market_value.toFixed(2)}`   : '—'}</td>
                      <td className={cls(p.unrealized_pl)}>
                        {p.unrealized_pl != null
                          ? `${p.unrealized_pl >= 0 ? '+' : ''}${p.unrealized_pl.toFixed(2)}`
                          : '—'}
                      </td>
                      <td className={cls(pct)}>
                        {pct != null ? `${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%` : '—'}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        )
      }
    </div>
  )
}
