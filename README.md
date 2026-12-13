# NSE India 5-day swing trading with delivery % and FII positioning

End-to-end ML project for the MLZoomcamp stock-markets course: scrape 11 years of daily data from
the National Stock Exchange of India, build one modelling table for the 500 most liquid Indian
stocks, predict which stocks will beat the Nifty 50 over the next 5 trading days, simulate several
trading strategies with Indian transaction costs, and automate the whole workflow (cron, Docker,
Telegram, broker API, dashboard).

## Headline results

| (TEST: 2024-01 to 2026-12, never used for any choice) | CAGR | Sharpe | Max drawdown |
|---|---|---|---|
| **Best strategy (chosen on 2023 VALID): top-20, probability sizing, "extend instead of sell"** | **12.0%** | **0.77** | -31.8% |
| Nifty 50 buy and hold | 5.9% | 0.49 | -15.8% |
| Nifty 500 buy and hold | 7.5% | 0.58 | -18.8% |

* The model (tuned XGBoost) has a small but **stable ranking edge**: the daily top decile beat the
  Nifty 50 over 5 days 51.1% of the time against a 46.4% base rate, and the 10 prediction deciles
  are almost perfectly ordered (from -0.53% to +0.27% average 5-day excess return).
* After realistic Indian costs (0.18% per side), the best strategy beat both benchmarks on CAGR
  over almost 3 test years, **but with about twice the drawdown**. The edge is concentrated in
  mid/small caps and is too thin for a weekly-rebalanced market-neutral book (the Nifty-hedged
  variant made ~0%).
* Honest caveat: 2023 (VALID) was a very strong year for Indian mid caps, so every strategy looked
  excellent there (CAGR 40-57%); the TEST numbers are the realistic ones.


## 1. Problem description

**Goal.** Every evening after the NSE close, rank the ~500 most liquid Indian stocks by the
probability that they will **outperform the Nifty 50 index over the next 5 trading days**
(entry at the next day's open, exit at the close 5 days after the signal), and turn the ranking
into a small long-only portfolio (at most 5 to 20 positions, with stop-loss, probability-based
position size and an optional market-regime filter or Nifty futures hedge). The output of the
daily run is a list of orders for the next session (`data/processed/latest_signals.csv`),
pushed to Telegram and optionally sent to a broker (Zerodha Kite Connect).

**Who would use it.** A retail or small-fund swing trader in India who wants a systematic,
data-driven shortlist every evening instead of discretionary stock picking, with a measured
track record against the obvious alternative: a Nifty 50 / Nifty 500 index fund.

**Why it is a new problem definition** (compared with the course's weekly strategy on US
large caps):
* a **different country and exchange** (NSE India, INR, Indian costs: 0.1% securities
  transaction tax per side, stamp duty);
* **India-specific features that do not exist for US data**: the daily **delivery
  percentage** (share of traded volume that is actually delivered rather than squared off
  intraday, a proxy for "real" buying) and the **participant-wise open interest** (how long or
  short foreign institutions (FII), domestic institutions (DII), proprietary desks and retail
  clients are in index and stock futures);
* a **point-in-time universe** of 500 stocks, re-ranked daily by liquidity, including stocks that
  later fell out or were delisted (no survivor bias);
* the target is **relative** (beat the index), which is what a stock picker is paid for.

## 2. Data sources

Everything comes from the public NSE archive `nsearchives.nseindia.com` (no API key, no login;
a **new data source**, not YFinance or FRED). Four files per trading day, 2016-01 to today:

| Source (file) | Content | Rows |
|---|---|---|
| Equity bhavcopy (`cmDDMMMYYYYbhav.csv.zip`, UDiFF `BhavCopy_NSE_CM_*.csv.zip` since 2024-07-08) | OHLC, previous close, volume, traded value, number of trades for every listed security | ~4.7M (all EQ securities) |
| Security-wise delivery (`MTO_DDMMYYYY.DAT`) | delivered quantity and delivery % per security | ~4.7M |
| All indices close (`ind_close_all_DDMMYYYY.csv`) | Nifty 50 OHLC + P/E, P/B, dividend yield; Nifty 500, Midcap 100, Smallcap 100, Bank; India VIX | one row per day |
| Participant-wise OI (`fao_participant_oi_DDMMYYYY.csv`) | long/short contracts of FII, DII, Pro and Client in index/stock futures and options | one row per day |

NSE's CDN temporarily blocks an IP after a burst of requests (HTTP 403), so the downloader uses
one shared rate limiter (about 3 requests per second) and backs off together when blocked.
Raw files and parsed tables are stored on disk / Hugging Face, **never in GitHub** (see 6).

**Dataset copy** (parsed source tables, modelling dataset, prices and trained models) on Hugging Face:
[`Haish4/nse-india-swing-top500`](https://huggingface.co/datasets/Haish4/nse-india-swing-top500).
Restore it with `python -m src.storage pull Haish4/nse-india-swing-top500`, or rebuild from scratch
with the download step.

**Split and bonus adjustment without a corporate-actions feed:** on an ex-date NSE reports the
*adjusted* previous close, so `close / prev_close - 1` is the clean daily return. Cumulating it
gives an adjusted price series; the same factor adjusts open/high/low.

**Final dataset:** **1,225,000** rows (date x stock), daily top-500 universe, 2017-01 to today
(2016 is used only as feature warm-up). **More than 1 million records.**

### Features (72 numeric + 11 categorical)
All of these are new compared with the lecture features except the plain momentum/volatility ones.

| Group | Features |
|---|---|
| Momentum | `ret_1d, ret_5d, ret_10d, ret_21d, ret_63d, ret_126d, ret_252d`, `mom_12_1` (12-month momentum skipping the last month), `gap` (open vs previous close), `close_loc` (close position in the day's range) |
| Volatility / risk | `vol_21d, vol_63d, vol_ratio, atr_14, hl_range`, `beta_63d` (vs Nifty), `idio_vol_63d` (residual volatility) |
| Technical | `rsi_14, macd_hist, bb_pos, close_sma20, close_sma50, close_sma200, dist_52w_high, dist_52w_low, days_since_52w_high` |
| Liquidity / order flow | `log_value_med63` (size proxy), `value_z_63` (abnormal traded value), `value_ratio_5_63`, `avg_trade_size_z` (big-ticket trading), `amihud_21d` (illiquidity) |
| **Delivery (NSE only)** | `deliv_pct`, `deliv_pct_5d`, `deliv_pct_z_63` (delivery surge vs own history), `deliv_value_ratio` (delivered value 5d vs 63d) |
| Relative strength | `rel_ret_5d, rel_ret_21d` (vs Nifty), `rel_ret_63d` (vs universe median) |
| Market | `nifty_ret_1d/5d/21d`, `nifty_close_sma200`, `nifty_vol_21d`, `vix`, `vix_chg_5d`, `vix_z_252`, `nifty_pe, nifty_pb, nifty_dy, pe_z_252` (valuation), `mid_vs_nifty_21d, small_vs_nifty_21d, bank_vs_nifty_21d` (style rotation) |
| Breadth (computed on the universe) | `breadth_sma50` (% above 50d SMA), `breadth_adv` (% up today), `breadth_52w_high`, `xs_dispersion_21d` |
| **FII/DII positioning (NSE only)** | `fii_idx_fut_long_ratio` (FII long / (long+short) in index futures) and its 5-day change, `fii_idx_put_call_ratio`, `fii_stock_fut_long_ratio`, `dii_stock_fut_long_ratio`, `client_idx_fut_long_ratio`, `pro_idx_fut_long_ratio` |
| Cross-sectional ranks | daily percentile rank of `ret_5d, ret_21d, ret_63d, deliv_pct_z_63, vol_21d, value_z_63, dist_52w_high`, and `liq_rank` |

## 3. Data transformations and EDA

`src/parse.py` turns raw files into four tidy parquet tables (incrementally); `src/transform.py`
joins them into **one data frame** and defines the feature sets:
`TO_PREDICT = [ret_fwd, nifty_fwd, excess_fwd, y_up, y_beat, y_strong]`, `NUMERIC`,
`CATEGORICAL` (one-hot encoded as dummies) and `KEYS`.

* `ret_fwd` = adjusted close 5 days after the signal / next day's open - 1
* `excess_fwd` = `ret_fwd` - same-window Nifty 50 return; `y_beat = excess_fwd > 0` (**the model target**), `y_strong = excess_fwd > 2%`

**Hand-made categorical features (11 dummy sets):** `dow`, `month`, `expiry_week` (last 5 trading
days of the month ~ F&O expiry), `size_bucket` (liquidity rank 1-100 / 101-250 / 251-500),
`vol_bucket` (volatility terciles, cut points from TRAIN only), `vix_regime` (calm / normal /
elevated / fear), `fii_regime` (FII index-futures long ratio bins), `trend_regime` (Nifty above or
below its 200-day SMA), `deliv_bucket`, `rsi_bucket`, `high52_bucket` (distance to the 52-week high).

**Split (chronological, 5-day purge gap at each border):** train 2017-2022, valid 2023 (all tuning
and strategy choices), **test 2024-01 to the latest labelled day** (reported once). The last 5
trading days have no target yet and are the `live` rows used for the next trades.

`src/eda.py` writes all figures to `reports/` (shown in `notebooks/01_research.ipynb`).

* **Targets** (`eda_targets.png`): the 5-day return has fat tails (std 5.9%, a few +100% / -60%
  events such as Yes Bank 2020). On average only **45.9%** of universe stocks beat the Nifty over
  5 days (the index is dominated by large caps and stocks have a right-skewed return), so
  `y_beat` is mildly imbalanced and its base rate drifts by year (2023 ~49%, 2025 ~45%).
* **Correlation with the 5-day excess return** (`eda_corr_excess.png`, Spearman on TRAIN): all
  single features are weak (|rho| < 0.07), as expected for returns. The strongest:
  * positioning: **retail clients long index futures is contrarian** (rho -0.065), **prop desks and
    FIIs long is positive** (+0.047, +0.038);
  * **low volatility wins** (`idio_vol_63d`, `vol_63d`, `atr_14` all negative), a well-known anomaly that
    is also present in India;
  * **delivery %** is positive (+0.034): stocks where a larger share of volume is actually delivered
    outperform; `deliv_pct_z_63` (a delivery surge) is positive too;
  * short-term reversal (`rank_ret_5d` negative), closeness to the 52-week high positive.
* **Buckets** (`eda_buckets.csv`): stocks with delivery >70% beat Nifty 47.6% of the time vs 43.9%
  for delivery <30%; the beat rate is higher during the last week of the month (49.3% vs 43.7%,
  F&O expiry effect) and when VIX is elevated.
* **Redundancy** (`eda_feature_heatmap.png`): the volatility features are strongly correlated with
  each other; tree models handle this, the logistic regression is regularised.

**Key difficulty found in EDA:** the label "beat the Nifty" mixes two things: *which* stocks
outperform (stock selection) and *whether the average mid/small cap beats the large-cap index this
week* (market timing, driven by the market-level features). The first version of the models learned
mostly the second part and it did not generalise (XGBoost's best validation model had **one tree**).
The fix: train on a **cross-sectional target** `y_xs` = beat the median stock of the same day,
and report the beat-the-Nifty metrics on top. The strategy only needs the daily ranking anyway.


## 4. Modelling

`src/train.py`. Target `y_xs` (beat the day's median stock over 5 days); 120 inputs (72 numeric +
47 dummy columns). Hyper-parameters tuned on VALID 2023 (`reports/best_params.json`,
`reports/xgb_tuning.csv`):

| Model | Tuning | VALID AUC | TEST AUC | TEST top-10% beat Nifty | TEST top-10% excess (5d) | TEST rank IC |
|---|---|---|---|---|---|---|
| DecisionTree (lecture) | depth 4-10 | 0.521 | 0.530 | 46.6% | -0.13% | 0.058 |
| RandomForest (lecture) | depth x max_features | 0.532 | 0.543 | 49.7% | +0.11% | 0.076 |
| LogisticRegression | C | 0.529 | 0.541 | 49.8% | +0.09% | 0.074 |
| MLP neural net (128-64-32) | width x L2 | 0.530 | 0.526 | 49.1% | +0.14% | 0.051 |
| **XGBoost** | 8-trial random search, early stopping | **0.548** | **0.544** | **51.1%** | **+0.27%** | **0.080** |
| Rank-average ensemble (XGB+RF+LR) | - | 0.539 | 0.546 | 50.7% | +0.16% | 0.082 |

Base rate of beating the Nifty on TEST: 46.4%. AUC around 0.54 sounds small, but for daily stock
ranking a rank IC of 0.08 with a positive information ratio is a usable signal. XGBoost was chosen
for the strategy because it had the best VALID top-decile excess return; the production model is
the same XGBoost refit on all labelled history (`models/xgb_final.joblib`).

**Custom decision rules on high-probability events:** (a) `sim1_threshold` only trades predictions
above the 95th percentile of VALID probabilities; (b) every strategy buys only the top-K of the day;
(c) position size grows with the daily probability rank (0.75x to 1.5x of the base weight).

Most important XGBoost features (`reports/xgb_feature_importance.csv`): market trend regime,
volatility bucket / idiosyncratic volatility, size bucket, VIX regime, distance to the 52-week high,
FII regime, breadth, abnormal traded value, **5-day delivery %**, retail index-futures positioning.


## 5. Trading simulation

`src/simulate.py`. Costs: 0.18% per side (STT 0.1%, stamp duty, exchange fees, ~0.05% slippage).
Entry at the next open, exit at the close 5 trading days after the signal.

### Vector simulations (fields `simN_invest`, `simN_net` for every prediction)
Non-overlapping weekly trades compounded, averaged over the 5 possible start weekdays:

| Strategy | Rule | VALID CAGR | TEST CAGR | TEST Sharpe | TEST max DD |
|---|---|---|---|---|---|
| sim1_threshold | p >= VALID 95th percentile | 22.2% | -0.6% | 0.07 | -32% |
| **sim2_top10** | top 10 per day | 38.3% | **5.1%** | 0.36 | -28% |
| sim3_top10_regime | top 10 only when Nifty > 200d SMA and VIX < 22 | 27.8% | 4.8% | **0.42** | **-18%** |
| sim4_top10_hedged | long top 10, short Nifty futures | 21.4% | 0.3% | 0.09 | -25% |
| sim5_top20 | top 20 per day | 27.8% | -0.1% | 0.07 | -29% |
| equal-weight universe | all 500 stocks, weekly | 8.3% | -15.8% | -0.81 | -45% |

Weekly full turnover costs ~19% a year, which is why the equal-weight universe line is so bad and
why the exact simulator's turnover control matters.

### Exact simulations (day-by-day cash account, `iterrows` over signals)
INR 10 lakh starting capital, reinvestment of gains, at most K concurrent positions, cash never
negative, position sizing by probability, stop-loss on the daily low, optional regime filter,
optional Nifty futures hedge, and **"extend instead of sell"** (a held stock that is picked again is
kept for another 5 days, saving two commissions):

| Strategy | VALID CAGR / Sharpe | TEST CAGR | TEST Sharpe | TEST max DD | TEST trades | Exposure |
|---|---|---|---|---|---|---|
| ex1_top10 | 53.6% / 3.08 | 10.2% | 0.62 | -33.1% | 710 | 99% |
| ex2_top10 + 8% stop + prob. sizing | 43.7% / 2.29 | 4.3% | 0.32 | -34.5% | 557 | 100% |
| ex3_top5 + stop + sizing | 57.0% / 2.12 | 7.9% | 0.44 | -32.5% | 421 | 100% |
| ex4_top10 + stop + sizing + **regime filter** | 38.1% / 2.13 | 6.1% | 0.51 | **-25.1%** | 387 | 66% |
| ex5_top10 + stop + sizing + **Nifty hedge** (long/short) | 10.1% / 0.75 | -0.1% | 0.07 | -27.7% | 601 | 100% |
| **ex6_top20 + sizing (best on VALID)** | 52.9% / **3.42** | **12.0%** | **0.77** | -31.8% | 673 | 100% |
| Nifty 50 | 17.4% / 1.71 | 5.9% | 0.49 | -15.8% | | |
| Nifty 500 | 22.9% / 2.20 | 7.5% | 0.58 | -18.8% | | |

![equity](reports/equity_test.png)
![rolling](reports/rolling_returns.png)

**Profitability discussion.**
* The strategy chosen on VALID (ex6) delivered **12.0% CAGR vs 5.9% (Nifty 50) and 7.5% (Nifty 500)**
  on TEST with a higher Sharpe (0.77 vs 0.49 / 0.58), so it beat a realistic benchmark on average.
  It got there with roughly **twice the benchmark drawdown** (-32%): it is a concentrated mid/small-cap
  book, and the Sept 2024 - Mar 2025 Indian mid-cap correction hit it hard (see the rolling 1-year
  return chart: it is below the index for part of 2025).
* The **8% stop-loss hurt** (ex2 vs ex1): Indian mid caps are volatile, the stop sells near local
  lows and the 5-day reversal effect then works against it. The **regime filter** cut drawdown from
  -33% to -25% at the cost of return: a reasonable choice for a risk-averse user.
* The **Nifty hedge removes most of the profit**: the edge over the index is small compared with
  the market return the long book collects, and it is mostly a mid/small-cap premium.
* Diversification (top 20 > top 10 > top 5 on Sharpe) and low turnover beat concentration.
  These numbers ignore taxes (15% short-term capital gains tax in India) and market impact for
  the smallest stocks, so a real implementation would earn less.

### Deep dive into the predictions (`src/analysis.py`, TEST)
* **Deciles** (`analysis_calibration_deciles.png`): mean 5-day excess return rises almost
  monotonically from -0.53% (decile 0) to +0.27% (decile 9). **The model is better at spotting losers
  than winners**, so a real long/short book with stock futures (only F&O stocks) or simply an
  "avoid list" for a discretionary trader is the most promising use.
* **By year**: top-decile hit rate 51.4% (2024), 50.6% (2025), 51.4% (2026), always 3.6-5.5 points
  above the base rate: the edge is stable, not one lucky year.
* **By month**: best in March, May and August (54-57% hit), worst in October and November (45-47%),
  around the Diwali / results-season months.
* **By size**: no edge in the top-100 large caps (49.9% vs 47.9% base) and a clear edge in ranks
  101-500 (52.1% vs 45.5-47.1%), which is why the strategy ends up in mid caps.
* **By VIX**: works in calm and elevated markets, not in "fear" (VIX > 22) where everything moves together.
* **Confident but badly wrong calls** (`analysis_wrong_vs_right.csv`) have higher volatility (35% vs
  26% annualised), lower liquidity rank (184 vs 124), lower delivery % (53% vs 58%) and are further from
  their 52-week high (-12% vs -9%), with a median worst intraday drawdown of -8.8%.
* **Ideas for improvement:** add a volatility cap or volatility-scaled sizing (the big losers are
  high-vol names); use sector data (NSE sector indices) to avoid sector crowding; train a dedicated
  "avoid" model and a stock-futures short leg; predict a 10-20 day horizon to cut costs further;
  add quarterly results dates and promoter-holding changes (also published by NSE) as features.


## 6. Automation

### Project layout
```
run_pipeline.py          entry point (cron / Docker / CLI), two regimes: download | file
dashboard.py             Streamlit monitoring dashboard
src/config.py            paths, universe, horizon, split dates, costs
src/download.py          incremental, rate-limited NSE downloader
src/parse.py             raw files -> 4 parquet tables (incremental)
src/transform.py         one modelling table, feature sets, targets, dummies, split
src/eda.py               EDA figures/tables -> reports/
src/train.py             DT, RF, LogReg, MLP, XGBoost (+ tuning), metrics, production model
src/simulate.py          vector + exact simulations, benchmarks, plots
src/analysis.py          deep dive on predictions (segments, calibration, wrong calls)
src/predict.py           latest-day signals + message
src/notify.py            Telegram (optional)
src/broker.py            Zerodha Kite Connect orders (dry run by default)
src/storage.py           push / pull data + models to a Hugging Face dataset repo
notebooks/00_workflow.ipynb   calls the src functions end to end (download -> latest trades)
notebooks/01_research.ipynb   all research figures and tables with outputs
cron/crontab.txt         daily + weekly schedules (Linux cron and Windows Task Scheduler)
Dockerfile
```

### Install
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Tested with Python 3.10.

### Run
```bash
# 1) first time, from scratch (~45 min download at a polite 3 requests/s, ~25 min research)
python run_pipeline.py --steps all

# 2) daily update (what cron runs): fetch only new days, parse only new files, rebuild, predict
python run_pipeline.py

# 3) offline / reproduce without downloading: restore the data, then use the files
python -m src.storage pull Haish4/nse-india-swing-top500
python run_pipeline.py --mode file                       # rebuild + latest trades
python run_pipeline.py --mode file --steps train simulate analysis predict
```

**Two regimes.** `--mode download` updates the data from NSE; `--mode file` never touches the
network and works from the parsed tables / dataset on disk (or restored from Hugging Face).

**Incremental loading and storage outside GitHub.** The downloader skips files already on disk and
remembers exchange holidays; `parse.py` only parses raw files whose date is not yet in the parquet
tables. The parsed tables, dataset and models are pushed to a Hugging Face dataset repo with
`python -m src.storage push Haish4/nse-india-swing-top500`; `data/` and `models/` are git-ignored.

**Cron.** `cron/crontab.txt`: weekdays at 19:30 IST (after NSE publishes the day's files) the daily
update runs and prints/sends the next session's orders; on Saturdays the models are retrained and the
strategies re-simulated. A Windows Task Scheduler line is included.

**Docker.**
```bash
docker build -t nse-swing .
docker run --rm -v $PWD/data:/app/data -v $PWD/models:/app/models nse-swing            # daily update
docker run --rm -p 8501:8501 -v $PWD/data:/app/data -v $PWD/reports:/app/reports nse-swing \
    streamlit run dashboard.py --server.address 0.0.0.0                                    # dashboard
```

### Bonus pieces
* **Telegram bot**: set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`; every daily run sends the trades.
* **Broker API**: `python -m src.broker --capital 500000` prints the order tickets (whole shares,
  CNC delivery, SL-M stop order at the stop price). With `KITE_API_KEY`, `KITE_ACCESS_TOKEN` and
  `--live` it sends them to Zerodha Kite Connect. Dry run is the default on purpose.
* **Dashboard**: `streamlit run dashboard.py` shows the latest signals, equity curves vs Nifty,
  strategy and model metrics and the history of live signals (`signals_history.csv` is appended
  by every run, so the live track record builds up automatically). To make it live, run the cron
  job and the dashboard on the same small VM (or the Docker image on any cloud VM).

*Research project, not investment advice.*
