"""Configuration constants for the volatility forecasting system."""

# 10 US large-cap test tickers (NYSE/NASDAQ) — switch to BSE later
TICKERS: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet",
    "AMZN": "Amazon",
    "JPM": "JPMorgan Chase",
    "JNJ": "Johnson & Johnson",
    "XOM": "Exxon Mobil",
    "PG": "Procter & Gamble",
    "NVDA": "NVIDIA",
    "BAC": "Bank of America",
}

# Trading days per year (US markets; Indian is also ~252)
TRADING_DAYS_PER_YEAR = 252

# Default lookback for training
DEFAULT_LOOKBACK_YEARS = 4

# Default rolling forecast train window
DEFAULT_TRAIN_WINDOW = 500

# Artifact store location
ARTIFACT_BASE_DIR = "~/.volcaster/artifacts"
MEMORY_DIR = "~/.volcaster/memory"

# Research paper anchor registry
RESEARCH_ANCHORS = {
    "PG2003": {
        "title": "Forecasting Volatility in Financial Markets: A Review",
        "role": "problem framing, context dependence",
    },
    "ABDL2003": {
        "title": "Modeling and Forecasting Realized Volatility",
        "role": "target construction from high-frequency data",
    },
    "ABCD2006": {
        "title": "Volatility and Correlation Forecasting",
        "role": "modern forecasting map, information sets",
    },
    "HL2005": {
        "title": "Does Anything Beat a GARCH(1,1)?",
        "role": "baseline humility, complexity skepticism",
    },
    "CORSI2009": {
        "title": "A Simple Approximate Long-Memory Model of Realized Volatility",
        "role": "HAR branch, multi-horizon persistence",
    },
    "HEAVY2010": {
        "title": "Realising the Future: HEAVY Models",
        "role": "realized measures in volatility dynamics",
    },
    "RGARCH2012": {
        "title": "Realized GARCH: A Joint Model for Returns and Realized Measures",
        "role": "measurement equation, realized GARCH branch",
    },
    "PATTON2011": {
        "title": "Volatility Forecast Comparison Using Imperfect Volatility Proxies",
        "role": "robust loss functions (QLIKE), proxy-aware evaluation",
    },
    "GW2006": {
        "title": "Tests of Conditional Predictive Ability",
        "role": "out-of-sample predictive ability tests",
    },
    "MCS2011": {
        "title": "The Model Confidence Set",
        "role": "survivor sets, robust model selection",
    },
    "ARCH1982": {"title": "ARCH Models", "role": "foundation of conditional variance"},
    "GARCH1986": {"title": "GARCH(1,1)", "role": "generalized ARCH, the benchmark"},
    "EGARCH1991": {"title": "EGARCH", "role": "asymmetric vol, log specification"},
    "GJR1993": {"title": "GJR-GARCH", "role": "asymmetric vol, threshold specification"},
}
