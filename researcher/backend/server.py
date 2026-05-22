"""The Researcher — FastAPI backend.

Proxies Alpaca paper trading data, yfinance fundamentals, and Gemini AI insights.
API keys never reach the frontend.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Generator

import yfinance as yf
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ── Load .env from regime-trader ──────────────────────────────────────────────
_ENV_PATH = Path(__file__).resolve().parent.parent.parent / "regime-trader" / ".env"
load_dotenv(_ENV_PATH)

ALPACA_KEY    = os.environ["ALPACA_API_KEY"]
ALPACA_SECRET = os.environ["ALPACA_SECRET_KEY"]
GEMINI_KEY    = os.getenv("GEMINI_API_KEY", "")

# ── Alpaca clients ────────────────────────────────────────────────────────────
from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient

_trading = TradingClient(ALPACA_KEY, ALPACA_SECRET, paper=True)
_data    = StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)

# ── Gemini client ─────────────────────────────────────────────────────────────
_gemini_model = None
if GEMINI_KEY:
    try:
        import google.generativeai as genai
        genai.configure(api_key=GEMINI_KEY)
        _gemini_model = genai.GenerativeModel("gemini-2.0-flash")
    except ImportError:
        pass  # library not installed yet

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="The Researcher API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = "AI-generated research. Not investment advice."


# ── Helpers ───────────────────────────────────────────────────────────────────

def _positions_raw() -> list[dict]:
    positions = _trading.get_all_positions()
    out = []
    for p in positions:
        entry = float(p.avg_entry_price)
        price = float(p.current_price)
        qty   = float(p.qty)
        mv    = float(p.market_value)
        pl    = float(p.unrealized_pl)
        plpc  = float(p.unrealized_plpc)
        out.append({
            "symbol":         p.symbol,
            "qty":            qty,
            "avg_entry":      entry,
            "current_price":  price,
            "market_value":   mv,
            "unrealized_pl":  pl,
            "unrealized_plpc": plpc * 100,
            "side": p.side.value if hasattr(p.side, "value") else str(p.side),
        })
    return out


def _yf_info(symbol: str) -> dict:
    try:
        return yf.Ticker(symbol).info or {}
    except Exception:
        return {}


def _graham_iv(info: dict, risk_free: float = 0.045) -> float | None:
    eps = info.get("trailingEps") or info.get("forwardEps")
    if not eps or eps <= 0:
        return None
    growth = (info.get("earningsGrowth") or info.get("revenueGrowth") or 0.10) * 100
    growth = max(min(growth, 25), 0)
    iv = eps * (8.5 + 2 * growth) * 4.4 / (risk_free * 100)
    return round(iv, 2)


def _verdict(price: float, iv: float | None, analyst_target: float | None) -> str:
    signals = []
    if iv:
        ratio = price / iv
        signals.append("undervalued" if ratio < 0.85 else "overvalued" if ratio > 1.15 else "fair")
    if analyst_target:
        upside = (analyst_target - price) / price
        signals.append("undervalued" if upside > 0.10 else "overvalued" if upside < -0.10 else "fair")
    if not signals:        return "No Data"
    if all(s == "undervalued" for s in signals): return "Undervalued"
    if all(s == "overvalued"  for s in signals): return "Overvalued"
    if all(s == "fair"        for s in signals): return "Fairly Valued"
    return "Mixed Signal"


def _build_valuations(positions: list[dict]) -> list[dict]:
    cards = []
    for p in positions:
        sym   = p["symbol"]
        price = p["current_price"]
        info  = _yf_info(sym)
        iv    = _graham_iv(info)
        at    = info.get("targetMeanPrice")
        cards.append({
            "symbol":          sym,
            "name":            info.get("longName") or sym,
            "price":           price,
            "graham_iv":       iv,
            "analyst_target":  at,
            "pe":              info.get("trailingPE") or info.get("forwardPE"),
            "eps_growth":      info.get("earningsGrowth"),
            "verdict":         _verdict(price, iv, at),
        })
    return cards


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/api/positions")
def get_positions():
    try:
        positions = _positions_raw()
        # Remap keys to match what Portfolio.jsx expects
        out = []
        for p in positions:
            out.append({
                "symbol":           p["symbol"],
                "qty":              p["qty"],
                "avg_entry_price":  p["avg_entry"],
                "current_price":    p["current_price"],
                "market_value":     p["market_value"],
                "unrealized_pl":    p["unrealized_pl"],
                "unrealized_plpc":  p["unrealized_plpc"] / 100,
            })
        return {"positions": out}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/feed")
def get_feed():
    try:
        positions = _positions_raw()
        symbols   = [p["symbol"] for p in positions] or ["SPY"]

        items = []

        # Price-move alerts
        for p in positions:
            plpc = p["unrealized_plpc"]
            if abs(plpc) >= 2.0:
                tag = "positive" if plpc > 0 else "alert"
                items.append({
                    "tag":      tag,
                    "symbol":   p["symbol"],
                    "headline": f"{p['symbol']} moved {'+' if plpc > 0 else ''}{plpc:.1f}% from entry",
                    "detail":   f"Entry ${p['avg_entry']:.2f}  ·  Now ${p['current_price']:.2f}",
                })

        # News
        seen = set()
        for sym in symbols[:5]:
            if sym in seen:
                continue
            seen.add(sym)
            try:
                for art in (yf.Ticker(sym).news or [])[:3]:
                    items.append({
                        "tag":      "news",
                        "symbol":   sym,
                        "headline": art.get("title", ""),
                        "detail":   art.get("publisher", ""),
                        "_ts":      art.get("providerPublishTime", 0),
                    })
            except Exception:
                pass

        items.sort(key=lambda x: x.pop("_ts", 0), reverse=True)
        return {"items": items}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/valuations")
def get_valuations():
    try:
        positions  = _positions_raw()
        valuations = _build_valuations(positions)
        return {"valuations": valuations}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/deepdive/{symbol}")
def get_deepdive(symbol: str):
    try:
        info    = _yf_info(symbol)
        iv      = _graham_iv(info)
        price   = info.get("currentPrice") or info.get("regularMarketPrice", 0)
        return {
            "symbol":         symbol,
            "name":           info.get("longName") or symbol,
            "price":          price,
            "change_pct":     info.get("regularMarketChangePercent"),
            "high_52w":       info.get("fiftyTwoWeekHigh"),
            "low_52w":        info.get("fiftyTwoWeekLow"),
            "market_cap":     info.get("marketCap"),
            "pe":             info.get("trailingPE") or info.get("forwardPE"),
            "eps":            info.get("trailingEps") or info.get("forwardEps"),
            "eps_growth":     info.get("earningsGrowth"),
            "graham_iv":      iv,
            "analyst_target": info.get("targetMeanPrice"),
            "div_yield":      info.get("dividendYield"),
            "beta":           info.get("beta"),
            "summary":        (info.get("longBusinessSummary") or "")[:400],
        }
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Insights (Gemini) ─────────────────────────────────────────────────────────

@app.post("/api/insights/trends")
def get_trends():
    if not _gemini_model:
        raise HTTPException(503, "GEMINI_API_KEY not configured or google-generativeai not installed.")
    try:
        positions  = _positions_raw()
        valuations = _build_valuations(positions)
        total_mv   = sum(p["market_value"] for p in positions) or 1

        pos_summary = [
            {
                "symbol":      p["symbol"],
                "weight_pct":  round(p["market_value"] / total_mv * 100, 1),
                "pl_pct":      round(p["unrealized_plpc"], 2),
                "price":       p["current_price"],
            }
            for p in positions
        ]

        prompt = f"""You are a portfolio analyst. Here are my current holdings:

POSITIONS:
{json.dumps(pos_summary, indent=2)}

VALUATIONS:
{json.dumps(valuations, indent=2)}

Generate exactly 3-5 cross-portfolio observations. Return ONLY valid JSON in this exact shape:
{{
  "trends": [
    {{
      "title": "short headline (under 8 words)",
      "observation": "one-sentence finding",
      "explanation": "2-3 sentences in plain English explaining why this matters",
      "severity": "info"
    }}
  ]
}}

severity must be one of: "info", "watch", "action".
Use "action" only for genuine risk or concentration concerns.
Reference specific symbols and numbers from the data.
Return ONLY the JSON object — no markdown, no explanation outside it."""

        response = _gemini_model.generate_content(prompt)
        raw = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        data = json.loads(raw)
        return data
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"Gemini returned non-JSON: {e}")
    except Exception as e:
        raise HTTPException(500, str(e))


class AskRequest(BaseModel):
    question: str


@app.post("/api/insights/ask")
def ask_question(req: AskRequest):
    if not _gemini_model:
        raise HTTPException(503, "GEMINI_API_KEY not configured or google-generativeai not installed.")

    try:
        positions  = _positions_raw()
        valuations = _build_valuations(positions)
        total_mv   = sum(p["market_value"] for p in positions) or 1

        context = json.dumps([
            {
                "symbol":     p["symbol"],
                "weight_pct": round(p["market_value"] / total_mv * 100, 1),
                "pl_pct":     round(p["unrealized_plpc"], 2),
            }
            for p in positions
        ])

        val_summary = json.dumps([
            {"symbol": v["symbol"], "verdict": v["verdict"],
             "graham_iv": v.get("graham_iv"), "analyst_target": v.get("analyst_target")}
            for v in valuations
        ])

        prompt = (
            "You are a knowledgeable financial educator helping a retail investor understand their portfolio. "
            "Be clear, direct, and helpful. Reference the user's actual holdings when relevant. "
            "Keep answers under 200 words. Never give buy/sell instructions — explain concepts and context only.\n\n"
            f"Portfolio: {context}\nValuations: {val_summary}\n\nQuestion: {req.question}"
        )

        def _stream() -> Generator:
            response = _gemini_model.generate_content(prompt, stream=True)
            for chunk in response:
                if chunk.text:
                    yield f"data: {chunk.text}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream")
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/api/health")
def health():
    return {
        "status":        "ok",
        "alpaca_key_set": bool(ALPACA_KEY),
        "gemini_key_set": bool(GEMINI_KEY),
    }
