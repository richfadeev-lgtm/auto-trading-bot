import React, { useState } from 'react'
import Feed from './components/Feed.jsx'
import Valuation from './components/Valuation.jsx'
import Portfolio from './components/Portfolio.jsx'
import Insights from './components/Insights.jsx'
import DeepDive from './components/DeepDive.jsx'

const TABS = ['Feed', 'Valuation', 'Portfolio', 'Insights']

export default function App() {
  const [tab, setTab] = useState('Feed')
  const [deepDive, setDeepDive] = useState(null)  // symbol string

  return (
    <div className="app">
      <header className="masthead">
        <h1>The Researcher</h1>
        <span className="tagline">Portfolio Intelligence · AI-Assisted</span>
      </header>

      <nav className="tab-bar">
        {TABS.map(t => (
          <button
            key={t}
            className={tab === t ? 'active' : ''}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </nav>

      <main className="tab-content">
        {tab === 'Feed'      && <Feed      onDeepDive={setDeepDive} />}
        {tab === 'Valuation' && <Valuation onDeepDive={setDeepDive} />}
        {tab === 'Portfolio' && <Portfolio onDeepDive={setDeepDive} />}
        {tab === 'Insights'  && <Insights  onDeepDive={setDeepDive} />}
      </main>

      <footer className="disclaimer">
        AI-generated research. Not investment advice.
      </footer>

      {deepDive && (
        <DeepDive symbol={deepDive} onClose={() => setDeepDive(null)} />
      )}
    </div>
  )
}
