"""
main.py
End-to-end pipeline:
1. Download historical daily prices for a ticker via yfinance
2. Engineer features (returns, moving averages, volatility, volume, RSI)
3. Label each day up/down based on next-day close
4. Train a classifier on a chronological train/test split
5. Backtest it HONESTLY against a coin-flip baseline and an "always up" baseline

Run:
    python src/main.py --ticker AAPL
    python src/main.py --ticker MSFT --period 5y --model logistic_regression
"""

import argparse

from data_loader import download_prices
from feature_engineering import build_features
from model import DirectionPredictor, chronological_split, run_honest_backtest


def run(ticker: str = "AAPL", period: str = "10y", model_type: str = "random_forest",
        test_fraction: float = 0.2):
    print(f"Downloading price history for {ticker} ({period})...")
    raw = download_prices(ticker, period=period)
    print(f"Loaded {len(raw)} trading days")

    print("\nEngineering features and labels...")
    df = build_features(raw)
    print(f"{len(df)} usable rows after feature engineering (rolling windows drop early rows)")

    train_df, test_df = chronological_split(df, test_fraction=test_fraction)
    print(f"Train: {len(train_df)} days | Test: {len(test_df)} days (most recent, held out)")

    up_rate_train = train_df["target"].mean()
    up_rate_test = test_df["target"].mean()
    print(f"Up-day rate -- train: {up_rate_train:.1%}, test: {up_rate_test:.1%}")

    print(f"\nTraining {model_type} classifier...")
    predictor = DirectionPredictor(model_type=model_type)
    predictor.fit(train_df)

    print("\nFeature importance:")
    print(predictor.feature_importance().to_string(index=False))

    print("\nHonest backtest -- model vs. baselines:")
    comparison = run_honest_backtest(predictor, test_df)
    print(comparison.to_string(index=False))

    print(
        "\nReality check: if the trained model isn't clearly and consistently beating "
        "'always predict up', that's not a bug -- it's the honest lesson here. Daily "
        "stock direction is very close to a random walk, and any edge these simple "
        "features find is usually small and fragile out-of-sample."
    )

    return predictor, df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock Movement Predictor")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Ticker symbol, e.g. AAPL, MSFT, ^GSPC")
    parser.add_argument("--period", type=str, default="10y", help="yfinance period, e.g. 5y, 10y, max")
    parser.add_argument("--model", choices=["random_forest", "logistic_regression"], default="random_forest")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of most recent days held out for testing")
    args = parser.parse_args()

    run(ticker=args.ticker, period=args.period, model_type=args.model, test_fraction=args.test_fraction)
