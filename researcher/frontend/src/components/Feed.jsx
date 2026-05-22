import React, { useEffect, useState } from 'react'

export default function Feed({ onDeepDive }) {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/feed')
      .then(r => r.json())
      .then(data => { setItems(data.items || []); setLoading(false) })
      .catch(e => { setError(e.message); setLoading(false) })
  }, [])

  if (loading) return <div className="loading">Loading feed…</div>
  if (error)   return <div className="error-banner">Feed error: {error}</div>

  return (
    <div>
      <h2 className="section-title">Portfolio Feed</h2>
      {items.length === 0
        ? <div className="empty">No alerts or news right now.</div>
        : (
          <div className="feed-list">
            {items.map((item, i) => (
              <div
                key={i}
                className="feed-item"
                onClick={() => item.symbol && onDeepDive(item.symbol)}
              >
                <div>
                  <span className={`feed-tag tag-${item.tag}`}>{item.tag}</span>
                </div>
                <div>
                  <div className="feed-headline">{item.headline}</div>
                  {item.detail && <div className="feed-detail">{item.detail}</div>}
                </div>
                <div className="feed-symbol">{item.symbol}</div>
              </div>
            ))}
          </div>
        )
      }
    </div>
  )
}
