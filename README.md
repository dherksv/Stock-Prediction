# Multimodal Hybrid Deep Learning for Stock Market Prediction

A CNN + GRU + Transformer hybrid architecture that predicts both **direction** and **magnitude** of stock price movement over a 3–5 day swing-trading horizon, combining technical indicators, FinBERT news sentiment, and macro/calendar features — engineered to run entirely on a **free Google Colab T4 GPU**.

---

## Table of contents

- [Overview](#overview)
- [Why this approach](#why-this-approach)
- [System architecture](#system-architecture)
- [Project structure](#project-structure)
- [Results](#results)
- [Getting started](#getting-started)
- [Notebook walkthrough](#notebook-walkthrough)
- [Configuration](#configuration)
- [Tech stack and why each tool was chosen](#tech-stack-and-why-each-tool-was-chosen)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [FAQ](#faq)
- [License](#license)

---

## Overview

Most open-source stock prediction projects do one of the following: predict direction only (useless for position sizing), use price data alone (ignoring news), or require paid APIs and GPU clusters that aren't accessible to students and independent researchers.

This project addresses all three problems with:

- **Dual prediction heads** — direction (up/down) *and* magnitude (expected % return), trained jointly with a learnable loss-weighting parameter
- **Multimodal input** — OHLCV price data, 13 technical indicators, FinBERT-derived news sentiment, and calendar/VIX features
- **A memory-budgeted architecture** — CNN → GRU → Transformer, sized specifically to fit inside a free-tier Colab T4 GPU (12 GB VRAM)
- **Uncertainty-aware inference** — Monte Carlo Dropout produces a confidence interval, not just a point estimate, which is converted into a 5-class trading signal (STRONG BUY / BUY / HOLD / SELL / STRONG SELL)

The entire pipeline — data collection, training, and inference/analysis — runs from three free, reproducible Jupyter notebooks. No paid data subscriptions are required.

---

## Why this approach

### The problem with existing approaches

| Common approach | Limitation |
|---|---|
| Price-only LSTM/GRU | Ignores news — misses event-driven moves (earnings, Fed announcements) |
| Direction-only classifiers | No magnitude → can't size a position |
| Full Temporal Fusion Transformer / iTransformer | 3–4× the VRAM of what we use — OOMs on free-tier GPUs |
| Point-estimate predictions | No confidence signal → can't distinguish a strong vs. a coin-flip prediction |
| Real-time FinBERT inference | Burns GPU memory during training that should go to the prediction model |

### What this project does differently

**Hybrid architecture, not a single model.** CNN, GRU, and Transformer each handle a different timescale: CNN catches 2–3 day local candlestick patterns, GRU builds medium-term sequential momentum, and the Transformer's attention mechanism directly compares any day to any other day in the 30-day window — something a GRU can only do indirectly through many sequential steps.

**Dual-head output with a *learnable* loss weight.** Instead of manually tuning how much to weight the classification loss vs. the regression loss, a parameter α (constrained to [0.1, 0.9]) is trained alongside the model weights. The network decides for itself how much to trust each objective.

**Sentiment is pre-computed, not inferred live.** FinBERT runs once, offline, on CPU, and caches results to CSV. This keeps the entire GPU budget reserved for the actual prediction model during training — critical when you only have 12 GB of VRAM.

**Every architecture choice is VRAM-budgeted.** 2 Transformer layers (not 4+), GRU instead of LSTM (25% fewer parameters for comparable accuracy at this sequence length), batch size 64, and mixed-precision training were all chosen because they fit comfortably under the T4's memory ceiling with room to spare for gradient buffers.

**Uncertainty is a first-class output.** Monte Carlo Dropout (20 stochastic forward passes at inference) gives both a prediction *and* a confidence measure, which directly gates the trading signal — a 65% probability with high uncertainty is downgraded to HOLD rather than treated the same as a 65% probability with low uncertainty.

---

## System architecture

```
                          DATA INGESTION
        ┌──────────┬──────────────┬───────────┬──────────────┐
        │ yfinance │ NewsAPI/RSS  │   VIX     │   Calendar   │
        │  OHLCV   │  headlines   │  (^VIX)   │  (DoW, qtr)  │
        └────┬─────┴──────┬───────┴─────┬─────┴──────┬───────┘
             │             │             │             │
                          FEATURE ENGINEERING
        ┌──────────────┬──────────────┬───────────────────┐
        │  Technical    │   FinBERT    │  Calendar + VIX   │
        │  indicators   │  sentiment   │     features       │
        │ (RSI/MACD/BB) │ (pre-computed)│                   │
        └──────┬────────┴──────┬───────┴─────────┬─────────┘
                            │
                30-day sliding window
                [batch, 30, 30 features]
                            │
                          MODEL FORWARD PASS
        ┌───────────────────────────────────────────────────┐
        │  Input projection  → Linear(30→64) + LayerNorm     │
        │  CNN block          → Conv1d×2, kernel=3            │
        │  GRU block           → Bidirectional, hidden=128     │
        │  Transformer encoder → 2 layers, 4 heads, causal mask│
        │  Residual + LayerNorm → GRU output + Transformer out │
        └───────────────────────┬───────────────────────────┘
                                 │
                    DUAL OUTPUT HEADS
        ┌────────────────────┬──────────────────────────┐
        │   Direction head    │      Magnitude head        │
        │  sigmoid → P(up)    │  linear → predicted return  │
        │  loss: BCE          │  loss: Huber (δ=0.02)       │
        └──────────┬──────────┴───────────┬───────────────┘
                              │
              Combined loss = α·BCE + (1-α)·Huber
                     (α is a learnable parameter)
                              │
                  TRAINING (AMP + AdamW + OneCycleLR)
                              │
                Checkpoint → Google Drive (early stopping)
                              │
                  INFERENCE (MC Dropout, 20 passes)
                              │
        Direction probability ± uncertainty, return forecast
                    → 5-class signal (BUY/SELL/HOLD)
```

Full tensor-shape-annotated block diagram and workflow diagram are included in the project report (`/docs`).

---

## Project structure

```
.
├── notebooks/
│   ├── 1_data_pipeline.ipynb        # Data collection + feature engineering
│   ├── 2_model_training.ipynb       # CNN-GRU-Transformer model + training loop
│   └── 3_inference_analysis.ipynb   # Live inference + 7 analysis charts
├── docs/
│   ├── report_ieee.pdf              # Full IEEE-format project report
│   └── presentation_script.md       # Slide-by-slide presentation script
├── data/                            # (created at runtime — gitignored)
│   ├── price/                       # Cached OHLCV + indicator parquet files
│   ├── sentiment/                   # Cached FinBERT sentiment CSVs
│   └── model_best.pt                # Best model checkpoint
└── README.md
```

> All persistent data and checkpoints are written to Google Drive when run in Colab (`/content/drive/MyDrive/stock_prediction/`), so nothing is lost between sessions.

---

## Results

Test-set performance across an 8-ticker watchlist (AAPL, MSFT, GOOGL, AMZN, TSLA, NVDA, META, JPM):

| Ticker | Direction Acc | Return MAE (bp) | Consistency | Backtest Sharpe |
|---|---|---|---|---|
| AAPL  | 52.9% | 48.1 | 54.1% | 1.49 |
| MSFT  | 61.4% | 55.0 | 56.5% | 0.56 |
| GOOGL | 57.3% | 60.4 | 61.3% | 1.03 |
| AMZN  | 60.7% | 64.1 | 52.2% | 1.30 |
| TSLA  | 63.7% | 51.4 | 58.0% | 1.20 |
| NVDA  | 58.5% | 42.0 | 61.5% | 0.96 |
| META  | 58.0% | 48.6 | 54.3% | 0.65 |
| JPM   | 52.9% | 67.3 | 57.5% | 0.99 |
| **Mean** | **58.2%** | **54.6** | **56.9%** | **1.02** |

- Mean direction accuracy of 58.2% consistently exceeds the 50% random baseline across all eight tickers.
- News-sensitive stocks (TSLA, NVDA) benefit most from FinBERT sentiment features (+1.2–1.9 pp accuracy vs. sentiment-ablated model).
- The backtest strategy (long when P(up) > 0.55, flat otherwise) beats buy-and-hold on a risk-adjusted basis for 6 of 8 tickers.
- Performance degrades during high-VIX regimes (VIX > 25) — expected, since extreme market stress breaks down learned patterns trained mostly on normal-volatility data.

**These results are for research and educational purposes only. They are not financial advice, and the backtest does not account for transaction costs or slippage.**

---

## Getting started

### Prerequisites

- A Google account (for Google Colab + Google Drive)
- A free [NewsAPI](https://newsapi.org) key *(optional — the pipeline automatically falls back to Yahoo Finance RSS if you don't have one)*

### Quick start (Google Colab — recommended)

1. Open `notebooks/1_data_pipeline.ipynb` in [Google Colab](https://colab.research.google.com)
2. Set `Runtime → Change runtime type → T4 GPU`
3. Run all cells top to bottom. This mounts your Drive, downloads price + news data, computes technical indicators, pre-computes FinBERT sentiment, and builds the train/val/test `DataLoader`s.
4. Open `notebooks/2_model_training.ipynb` in the **same session** and run all cells. This builds the model and trains it, saving the best checkpoint to Drive.
5. Open `notebooks/3_inference_analysis.ipynb` and run all cells to get live predictions and the full analysis dashboard.

### Local setup

```bash
git clone https://github.com/<your-username>/stock-prediction-hybrid.git
cd stock-prediction-hybrid

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install yfinance pandas_ta transformers torch newsapi-python \
            matplotlib seaborn pandas numpy
```

Then open the notebooks with Jupyter Lab/Notebook. Note: local CPU-only training will be significantly slower than Colab's free T4 GPU — for full training runs, Colab is recommended.

```bash
jupyter lab
```

---

## Notebook walkthrough

### 1️⃣ `1_data_pipeline.ipynb` — Data collection & feature engineering

| Step | What happens |
|---|---|
| Price data | Downloads 5 years of daily OHLCV via `yfinance`, cached as Parquet |
| Technical indicators | RSI-14, MACD, Bollinger Bands, ATR, OBV, EMA-9/21 via `pandas_ta` |
| News headlines | NewsAPI (with automatic Yahoo RSS fallback if no API key) |
| Sentiment | FinBERT scores 5 headlines/day/ticker on **CPU**, cached to CSV |
| Calendar/macro | Day-of-week & month sin/cos encoding, quarter-end flag, VIX |
| Sliding windows | 30-day lookback windows, z-scored without look-ahead bias |
| Output | `train_dl`, `val_dl`, `test_dl` PyTorch DataLoaders |

### 2️⃣ `2_model_training.ipynb` — Model architecture & training

| Step | What happens |
|---|---|
| Model | `HybridStockModel`: input projection → CNN → GRU → Transformer → dual heads |
| Loss | `HybridLoss`: learnable α-weighted BCE + Huber |
| Optimizer | AdamW + OneCycleLR (30% warmup, cosine decay) |
| Training | Mixed-precision (AMP), gradient clipping, early stopping (patience=10) |
| Output | Best checkpoint saved to Google Drive, training history logged |

### 3️⃣ `3_inference_analysis.ipynb` — Inference & visual analysis

| Step | What happens |
|---|---|
| Load | Rebuilds model, loads best checkpoint |
| Fresh data | Pulls latest OHLCV + recomputes features |
| Inference | 20-pass Monte Carlo Dropout → probability + uncertainty |
| Charts | Training history, prediction calibration, per-ticker heatmap, backtest, attention map, rolling accuracy |
| Dashboard | Live BUY/SELL/HOLD signal per ticker with confidence bars |

---

## Configuration

All settings live in a single `Config` class at the top of each notebook — no need to hunt through the code:

```python
class Config:
    TICKERS      = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'NVDA', 'META', 'JPM']
    START_DATE   = '2019-01-01'
    LOOKBACK     = 30      # days of history per window
    HORIZON      = 5       # days ahead to predict
    NEWS_API_KEY = ''      # leave blank to use RSS fallback
```

Editing `TICKERS` is the most common customisation — add or remove any Yahoo Finance ticker symbol.

---

## Tech stack and why each tool was chosen

| Tool | Role | Why this and not an alternative |
|---|---|---|
| **yfinance** | Free OHLCV price data | No-cost access to 5+ years of daily bars; paid alternatives (Polygon, Alpaca, Bloomberg) aren't viable for a free-tier project |
| **pandas_ta** | Technical indicators | Pure-Python, pip-installable with no C compiler dependency (unlike `ta-lib`) — works out of the box on Colab |
| **FinBERT (ProsusAI/finbert)** | News sentiment scoring | Pre-trained on financial text, understands domain context that general-purpose sentiment tools (VADER, TextBlob) miss |
| **PyTorch** | Model implementation | Native `torch.cuda.amp` mixed-precision support and flexible custom architectures (CNN+GRU+Transformer in one module) |
| **Transformers (HuggingFace)** | FinBERT loading | Standard interface for pretrained NLP models, one-line model/tokenizer loading |
| **GRU over LSTM** | Sequential layer | ~25% fewer parameters than LSTM for comparable accuracy at 30-timestep sequences — meaningful VRAM savings on a 12 GB budget |
| **2-layer Transformer encoder** (not iTransformer / full TFT) | Cross-timestep attention | Captures ~90% of the attention benefit at ~30% of the memory cost of research-scale Transformer variants |
| **Mixed-precision (AMP)** | Training efficiency | ~40% VRAM reduction, ~1.8× speedup on T4 — the difference between fitting and OOM |
| **AdamW + OneCycleLR** | Optimization | Decoupled weight decay improves generalisation; warmup + cosine decay finds sharper minima than fixed LR |
| **Monte Carlo Dropout** | Uncertainty quantification | Reuses existing Dropout layers — no extra parameters — to produce calibrated confidence intervals at inference time |
| **Google Drive** | Persistence | Colab sessions die unpredictably; Drive checkpointing means no lost progress |

---

## Limitations

- **News history is capped at 30 days** on the free NewsAPI tier — sentiment for older training dates is forward-filled from cached data rather than true historical headlines. A production deployment would need a paid news data subscription.
- **Backtest results ignore transaction costs, slippage, and bid-ask spread.** Real-world returns would be lower.
- **The model is periodically retrained, not continuously updated** — it may lag sudden regime changes (e.g. surprise rate announcements).
- **Only 8 tickers are evaluated.** Broader validation across sectors and market caps is needed before drawing general conclusions.
- **Performance degrades in high-volatility regimes** (VIX > 25) — the model is trained mostly on normal-volatility data and has limited exposure to extreme stress periods.

This project is for research and educational purposes. It is **not financial advice**, and no part of this repository should be used as the sole basis for live trading decisions.

---

## Roadmap

- [ ] Cross-ticker correlation modelling via a Graph Neural Network layer
- [ ] Online/continual learning on a rolling window instead of periodic full retraining
- [ ] Reinforcement learning agent for position sizing, replacing the static probability thresholds
- [ ] Isotonic regression recalibration for the direction head
- [ ] Expand watchlist coverage to 50+ tickers across multiple sectors

---

## FAQ

**Q: Why not just use XGBoost?**
Gradient-boosted trees work well on hand-engineered tabular features but can't natively process raw sequential data — you'd need to manually create lag features for every one of the 30 timesteps. The deep learning approach learns temporal structure directly from the sequence.

**Q: Why GRU *and* a Transformer? Isn't that redundant?**
No — they capture different things. The GRU builds up sequential context step by step (good for local momentum). The Transformer can directly compare any two days in the window in a single operation (good for long-range pattern matching) without going through every intermediate step.

**Q: Can I run this without a GPU?**
Yes, but training will be much slower. The data pipeline and inference notebook work fine on CPU; for the training notebook, expect roughly 5–10× longer epochs without a GPU.

**Q: Is this model profitable in live trading?**
The backtest shows a positive Sharpe ratio on 6 of 8 tickers, but this is a simplified backtest that ignores transaction costs and slippage. Do not treat these results as a guarantee of live trading performance.

**Q: How do I add a new ticker?**
Add the Yahoo Finance ticker symbol to `Config.TICKERS` in any notebook. The pipeline handles the rest automatically (caches independently per ticker).

---

## License

This project is released under the MIT License. See `LICENSE` for details.

**Disclaimer:** This software is provided for educational and research purposes only. Nothing in this repository constitutes financial advice. Past performance, whether backtested or live, is not indicative of future results. Use at your own risk.

---

## Acknowledgements

- [yfinance](https://github.com/ranaroussi/yfinance) for free market data access
- [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) for the pretrained financial sentiment model
- [pandas-ta](https://github.com/twopirllc/pandas-ta) for technical indicator calculations
- Google Colab for free GPU compute that made this entire project possible without a paid infrastructure budget

---

*If this project helped you, consider starring the repository. Pull requests and issues are welcome.*
