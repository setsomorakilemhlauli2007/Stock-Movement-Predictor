# Stock Movement Predictor 📈📉

Predicts whether a stock goes **up or down the next trading day** —
direction, not price. Exact prices are basically impossible to predict;
honestly confronting that is the whole point of this project.

Built on free historical prices from [yfinance](https://github.com/ranaroussi/yfinance).

## How it works

1. **Data** (`src/data_loader.py`) — downloads daily OHLCV price history for
   any ticker via yfinance, cached locally as CSV.
2. **Features & labels** (`src/feature_engineering.py`):
   - Past returns (1, 5, 10-day)
   - Moving averages (5, 10, 20-day) and price-vs-MA ratios
   - Rolling volatility
   - Volume change and volume-vs-average
   - RSI (14-day momentum indicator)
   - **Label**: 1 if tomorrow's close > today's close, else 0
3. **Model & honest backtest** (`src/model.py`) — trains a Random Forest (or
   logistic regression) on a **chronological** train/test split (never
   shuffle time series data), then compares it against two baselines:
   - **Coin flip** — random 50/50 guess, averaged over 1,000 trials
   - **"Always predict up"** — naive, but surprisingly hard to beat, since
     stocks drift upward more often than not over the long run

## Setup & usage

```bash
pip install -r requirements.txt

python src/main.py --ticker AAPL
python src/main.py --ticker MSFT --period 5y --model logistic_regression
```

Output includes: feature importances, and a side-by-side accuracy
comparison of the trained model vs. both baselines on held-out (most
recent) data.

## The honest lesson

Don't be surprised, or disappointed, if the trained model barely beats
"always predict up," and "always predict up" barely beats a coin flip.
Daily stock direction is close to a random walk — that's not a failure of
the code, it's close to the actual efficient-market reality. The value of
this project is in building the pipeline (features, time-aware splitting,
honest baselines) and *seeing* that reality for yourself, rather than
fooling yourself with a backtest that looks better than it is.

Common ways people accidentally cheat this kind of backtest (all avoided
here):
- Shuffling time series data before splitting train/test (leaks the future
  into training)
- Using features computed with future information (e.g. a moving average
  that includes today's *and* tomorrow's price)
- Comparing only to a coin flip, and never to "always predict up" — which
  is the much tougher, more realistic baseline

## Project structure

```
stock-movement-predictor/
├── data/                       # cached price data (git-ignored)
├── src/
│   ├── data_loader.py          # yfinance download + caching
│   ├── feature_engineering.py  # returns, moving averages, volatility, RSI, labels
│   ├── model.py                # classifier + honest baseline backtest
│   └── main.py                 # CLI entry point
├── notebooks/                  # exploratory analysis (optional)
├── requirements.txt
└── README.md
```

## What this project demonstrates

- **Time series feature engineering** without lookahead leakage
- **Binary classification** applied to a genuinely hard, noisy real-world
  problem
- Why **honest baselines** matter — and why markets are so hard to predict

## Credits

- Data: [yfinance](https://github.com/ranaroussi/yfinance)
- Inspired by: [034adarsh/Stock-Price-Prediction-Using-LSTM](https://github.com/034adarsh/Stock-Price-Prediction-Using-LSTM)
  (judged honestly against a simple baseline, as recommended)
