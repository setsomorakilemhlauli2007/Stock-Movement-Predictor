"""
data_loader.py
Downloads historical daily price data for a ticker using yfinance
(https://github.com/ranaroussi/yfinance), and caches it locally as CSV.
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def download_prices(ticker: str, period: str = "10y", interval: str = "1d", force: bool = False) -> pd.DataFrame:
    """
    Download (or load cached) daily OHLCV price history for a ticker.

    ticker:   e.g. "AAPL", "MSFT", "^GSPC"
    period:   yfinance period string, e.g. "5y", "10y", "max"
    interval: "1d" for daily bars (this project is about next-day direction)
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    cache_path = os.path.join(DATA_DIR, f"{ticker.replace('^', '')}_{period}_{interval}.csv")

    if os.path.exists(cache_path) and not force:
        df = pd.read_csv(cache_path, parse_dates=["Date"], index_col="Date")
        return df

    try:
        import yfinance as yf
    except ImportError:
        raise ImportError("yfinance is not installed. Run: pip install yfinance")

    print(f"Downloading {ticker} ({period}, {interval}) from Yahoo Finance...")
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}'. Check the symbol is correct.")

    # yfinance sometimes returns MultiIndex columns for a single ticker; flatten if so
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"
    df.to_csv(cache_path)
    print(f"Saved {len(df)} rows to {cache_path}")
    return df


if __name__ == "__main__":
    df = download_prices("AAPL", period="10y")
    print(df.head())
    print(f"\n{len(df)} trading days loaded for AAPL")
