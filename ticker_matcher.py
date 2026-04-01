"""
Load and match stock tickers from multiple exchanges — pure Python.

Downloads from:
  - NYSE, NASDAQ, AMEX via NASDAQ screener API
  - BSE India API
Caches locally. Falls back to indices-only if all APIs are unreachable.
"""

import logging
import re
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

_SCREENER_URL = "https://api.nasdaq.com/api/screener/stocks?tableType=listed&exchange={exchange}&limit=5000&offset=0"
BSE_EQUITY_URL = "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?Group=&Atea=&Status=Active"
US_EXCHANGES = ["nyse", "nasdaq", "amex"]

US_CACHE_FILE = Path("/tmp/us_tickers.csv")
BSE_CACHE_FILE = Path("/tmp/bse_tickers.csv")

INDEX_TICKERS: dict[str, str] = {
    "SENSEX": "BSE Sensex",
    "NIFTY": "Nifty 50",
    "BANKNIFTY": "Bank Nifty",
    "SPX": "S&P 500",
    "DJIA": "Dow Jones",
    "NASDAQ": "Nasdaq Composite",
    "GOLD": "Gold",
    "SILVER": "Silver",
    "CRUDEOIL": "Crude Oil",
    "NATURALGAS": "Natural Gas",
    "COPPER": "Copper",
}


def _download_us_tickers() -> dict[str, str]:
    all_tickers = {}
    for exchange in US_EXCHANGES:
        try:
            headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
            url = _SCREENER_URL.format(exchange=exchange)
            with httpx.Client(timeout=30, headers=headers, follow_redirects=True) as client:
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
            for row in data.get("data", {}).get("table", {}).get("rows", []):
                symbol = row.get("symbol", "").strip().upper()
                name = row.get("name", "").strip()
                if symbol and name and "/" not in symbol:
                    all_tickers[symbol] = name
        except Exception as e:
            logger.warning(f"Failed to download {exchange.upper()} tickers: {e}")
    if all_tickers:
        _save_cache(US_CACHE_FILE, all_tickers)
    return all_tickers


def _download_bse_tickers() -> dict[str, str]:
    try:
        headers = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.bseindia.com/", "Accept": "application/json"}
        with httpx.Client(timeout=15, headers=headers) as client:
            resp = client.get(BSE_EQUITY_URL)
            resp.raise_for_status()
            data = resp.json()
        tickers = {}
        for item in data:
            name = item.get("scrip_name", "") or item.get("SCRIP_NAME", "")
            symbol = item.get("scrip_id", "") or item.get("SCRIP_ID", "")
            if symbol and name:
                tickers[symbol.strip().upper()] = name.strip()
        if tickers:
            _save_cache(BSE_CACHE_FILE, tickers)
            return tickers
    except Exception as e:
        logger.warning(f"Failed to download BSE tickers: {e}")
    return {}


def _save_cache(path: Path, tickers: dict[str, str]) -> None:
    with open(path, "w") as f:
        for sym, name in tickers.items():
            f.write(f"{sym},{name}\n")


def _load_cache(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    tickers = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",", 1)
            if len(parts) == 2:
                tickers[parts[0]] = parts[1]
    return tickers


def load_all_tickers() -> dict[str, str]:
    """Load tickers from all exchanges. API -> cache -> indices-only fallback."""
    us = _download_us_tickers()
    if not us:
        us = _load_cache(US_CACHE_FILE)

    bse = _download_bse_tickers()
    if not bse:
        bse = _load_cache(BSE_CACHE_FILE)

    tickers = {}
    tickers.update(bse)
    tickers.update(us)
    tickers.update(INDEX_TICKERS)
    return tickers


_NAME_SUFFIXES = re.compile(
    r"\b(Ltd|Limited|Inc|Incorporated|Corporation|Corp|Company|Co|"
    r"Industries|India|Holdings|Group|Common Stock|Class [A-Z]|"
    r"Ordinary Shares|American Depositary Shares|ADR|ADS|"
    r"New York Registry Shares)\b",
    re.IGNORECASE,
)


def build_match_patterns(tickers: dict[str, str]) -> dict[str, re.Pattern]:
    patterns = {}
    for symbol, name in tickers.items():
        parts = []
        if len(symbol) >= 3:
            parts.append(re.escape(symbol))
        name_clean = _NAME_SUFFIXES.sub("", name).strip()
        name_clean = re.sub(r"\s+", " ", name_clean).strip(" .,")
        if len(name_clean) >= 4:
            parts.append(re.escape(name_clean))
        if parts:
            pattern_str = r"\b(" + "|".join(parts) + r")\b"
            patterns[symbol] = re.compile(pattern_str, re.IGNORECASE)
    return patterns


def match_article(title: str, patterns: dict[str, re.Pattern]) -> list[str]:
    return [sym for sym, pat in patterns.items() if pat.search(title)]


def match_articles(articles: list[dict], tickers: dict[str, str] | None = None) -> dict:
    """Match a list of articles against all tickers. Returns structured results."""
    if tickers is None:
        tickers = load_all_tickers()
    patterns = build_match_patterns(tickers)

    matched = []
    for art in articles:
        matched_syms = match_article(art["title"], patterns)
        if matched_syms:
            art["matched_tickers"] = matched_syms
            art["ticker_details"] = [
                {"symbol": s, "name": tickers.get(s, "")} for s in matched_syms
            ]
            matched.append(art)

    return {"matched_articles": matched, "total_tickers": len(tickers)}
