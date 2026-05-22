import React, { useEffect, useState, useRef } from 'react'

function TrendCards({ trends }) {
  if (!trends || trends.length === 0) return <div className="empty">No trends found.</div>
  return (
    <div className="trend-cards">
      {trends.map((t, i) => (
        <div key={i} className={`trend-card severity-${t.severity || 'info'}`}>
          <div className="trend-title">{t.title}</div>
          <div className="trend-obs">{t.observation}</div>
          <div className="trend-expl">{t.explanation}</div>
        </div>
      ))}
    </div>
  )
}

const CONCEPTS = [
  { title: 'P/E Ratio', body: 'Price-to-Earnings: how much you pay per dollar of profit. A high P/E means the market expects strong growth; a low P/E may signal value or trouble.' },
  { title: 'Graham Intrinsic Value', body: 'Ben Graham\'s formula: IV = EPS × (8.5 + 2g) × 4.4 / Y. Where g is expected growth (%) and Y is the current AAA bond yield. A price below IV suggests a margin of safety.' },
  { title: 'HMM Regime', body: 'A Hidden Markov Model trained on SPY returns and volatility to infer the latent market regime (Low-Vol Bull, Mid-Vol, High-Vol Bear, etc.) that drives position sizing.' },
  { title: 'Volatility Targeting', body: 'Scales position size so each holding contributes roughly equal risk. If a stock\'s realized vol is 2× SPY\'s, the position is halved to keep portfolio-level risk constant.' },
  { title: 'ATR Stop', body: 'Average True Range stop: exit price = entry − N × ATR. The multiplier N widens when stops are hit too often (volatile stock) and tightens when rarely triggered.' },
  { title: 'OPG Order', body: 'Opening Price Guarantee: an Alpaca order type that fills at the official 9:30 AM open price. Submitted after 7 PM ET the prior evening so the backtester\'s "fill at next open" assumption holds.' },
]

function ConceptCards() {
  const [open, setOpen] = useState(null)
  return (
    <div className="concept-cards">
      {CONCEPTS.map((c, i) => (
        <div key={i} className="concept-card">
          <div className="concept-header" onClick={() => setOpen(open === i ? null : i)}>
            <span className="concept-title">{c.title}</span>
            <span className="chevron">{open === i ? '▲' : '▼'}</span>
          </div>
          {open === i && <div className="concept-body">{c.body}</div>}
        </div>
      ))}
    </div>
  )
}

function AskBox() {
  const [question, setQuestion] = useState('')
  const [answer, setAnswer]     = useState('')
  const [loading, setLoading]   = useState(false)
  const abortRef = useRef(null)

  async function handleAsk() {
    if (!question.trim() || loading) return
    setAnswer('')
    setLoading(true)

    if (abortRef.current) abortRef.current.abort()
    abortRef.current = new AbortController()

    try {
      const res = await fetch('/api/insights/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question }),
        signal: abortRef.current.signal,
      })

      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        setAnswer(err.detail || 'Error contacting AI.')
        setLoading(false)
        return
      }

      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let buf = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buf += decoder.decode(value, { stream: true })
        const lines = buf.split('\n')
        buf = lines.pop()
        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const chunk = line.slice(6)
            if (chunk === '[DONE]') continue
            setAnswer(prev => prev + chunk)
          }
        }
      }
    } catch (e) {
      if (e.name !== 'AbortError') setAnswer('Stream error: ' + e.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="ask-box">
      <h3>Ask About Your Portfolio</h3>
      <div className="ask-input-row">
        <input
          className="ask-input"
          placeholder="e.g. Why is AAPL flagged as overvalued?"
          value={question}
          onChange={e => setQuestion(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && handleAsk()}
        />
        <button className="ask-btn" onClick={handleAsk} disabled={loading || !question.trim()}>
          {loading ? 'Thinking…' : 'Ask'}
        </button>
      </div>
      {(answer || loading) && (
        <div className="ask-answer">
          {answer}
          {loading && <span className="cursor" />}
        </div>
      )}
    </div>
  )
}

export default function Insights({ onDeepDive }) {
  const [trends, setTrends]   = useState(null)
  const [loadingT, setLoadingT] = useState(true)
  const [errorT, setErrorT]   = useState(null)

  useEffect(() => {
    fetch('/api/insights/trends', { method: 'POST' })
      .then(r => r.json())
      .then(data => { setTrends(data.trends || []); setLoadingT(false) })
      .catch(e => { setErrorT(e.message); setLoadingT(false) })
  }, [])

  return (
    <div className="insights-grid">
      <div>
        <h2 className="section-title">AI Trends</h2>
        {loadingT
          ? <div className="loading">Analyzing portfolio…</div>
          : errorT
            ? <div className="error-banner">Trends error: {errorT}</div>
            : <TrendCards trends={trends} />
        }
      </div>

      <div>
        <h2 className="section-title">Concepts</h2>
        <ConceptCards />
      </div>

      <div>
        <h2 className="section-title">Ask</h2>
        <AskBox />
      </div>
    </div>
  )
}
