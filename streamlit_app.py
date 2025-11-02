import time
from typing import Dict

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="AutoTrader v2 — Frosted Intelligence", layout="wide")

COINGECKO_BASE = "https://api.coingecko.com/api/v3"
SYMBOL_TO_ID = {
    "btc": "bitcoin",
    "eth": "ethereum",
    "sol": "solana",
    "bnb": "binancecoin",
    "xrp": "ripple",
    "ada": "cardano",
    "dot": "polkadot",
    "matic": "matic-network",
    "avax": "avalanche-2",
    "doge": "dogecoin"
}

# ===================== Frosted Glass Theme (UX) =====================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&family=Inter:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap');

:root {
  --bg: #0b0b0d;
  --glass: rgba(255,255,255,0.06);
  --border: rgba(255,255,255,0.12);
  --text: #f5f6f8;
  --dim: #b4b5b8;
  --accent1: #ffb347;
  --accent2: #56ccf2;
}

/* общий фон */
html, body, [data-testid="stAppViewContainer"], .block-container {
  background: var(--bg) !important;
  color: var(--text) !important;
}
.block-container { padding-top: 14px; }

/* типографика */
h1,h2,h3,h4,h5 { font-family: 'Manrope', system-ui, sans-serif; letter-spacing: 0.2px; }
p, div, span, label { font-family: 'Inter', system-ui, sans-serif; }
code, pre, kbd { font-family: 'IBM Plex Mono', ui-monospace, monospace; }

/* верхний бар */
header, [data-testid="stHeader"] {
  background: var(--bg) !important; border-bottom: 0 !important; box-shadow: none !important;
}

/* ===== sidebar: светлое стекло + чёрный текст ===== */
section[data-testid="stSidebar"] > div {
  background: rgba(255,255,255,0.65) !important;
  border-right: 1px solid rgba(0,0,0,0.1);
  backdrop-filter: blur(12px);
  color: #0b0b0d !important;
}
section[data-testid="stSidebar"] * { color: #0b0b0d !important; }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {
  color: #0b0b0d !important; opacity: 0.95;
}

/* карточки и hero-блоки на чёрном фоне */
.card {
  background: var(--glass);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 14px 16px;
  backdrop-filter: blur(12px);
  box-shadow: 0 8px 30px rgba(0,0,0,0.15);
}
.metric { font-size: 26px; font-weight: 800; }
.metric-sub { color: var(--dim); font-size: 12px; }
.hero {
  background: var(--glass);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 18px 20px;
  backdrop-filter: blur(18px);
  position: relative;
  overflow: hidden;
}
.hero:before {
  content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
  background: radial-gradient(closest-side, rgba(255,179,71,0.18), transparent); filter: blur(6px);
}
.hero:after {
  content: ""; position: absolute; left: -60px; bottom: -60px; width: 260px; height: 260px;
  background: radial-gradient(closest-side, rgba(86,204,242,0.18), transparent); filter: blur(6px);
}

/* таблицы */
[data-testid="stStyledDataFrame"] { color: var(--text) !important; }
thead tr th { color: var(--text) !important; white-space: nowrap; border-bottom: 1px solid var(--border) !important; }
tbody tr td { color: var(--text) !important; border-bottom: 1px solid rgba(255,255,255,0.06) !important; }

/* ===== контролы ===== */
/* поля и инпуты в сайдбаре — белые с чёрным текстом */
section[data-testid="stSidebar"] .stNumberInput input,
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] div[data-baseweb="input"] input {
  background: #ffffff !important; color: #0b0b0d !important;
}
section[data-testid="stSidebar"] .stNumberInput > div,
section[data-testid="stSidebar"] .stTextInput > div,
section[data-testid="stSidebar"] .stSelectbox > div,
section[data-testid="stSidebar"] .stMultiSelect > div[role="combobox"],
section[data-testid="stSidebar"] .stSlider > div {
  background: #ffffff !important; color: #0b0b0d !important;
  border: 1px solid #cfcfcf !important; border-radius: 10px !important;
}

/* дропдауны светлые */
section[data-testid="stSidebar"] ul[role="listbox"] {
  background: #ffffff !important; color: #0b0b0d !important; border: 1px solid #cfcfcf !important;
}

/* в основной области — белый текст */
main *:not(section[data-testid="stSidebar"] *) { color: #f5f6f8 !important; }

/* кнопки */
.stDownloadButton > button, .stButton > button {
  background: linear-gradient(90deg, var(--accent1), var(--accent2)) !important;
  color: #0a0a0a !important; border: 1px solid transparent !important;
  border-radius: 12px !important; font-weight: 700; transition: all .25s ease;
}
.stDownloadButton > button:hover, .stButton > button:hover {
  background: transparent !important; color: var(--text) !important;
  border-color: var(--accent2) !important; box-shadow: 0 0 0 2px rgba(86,204,242,0.35) inset;
}

/* фон у графиков Plotly */
.js-plotly-plot .plotly .bg { fill: rgba(255,255,255,0.03) !important; }
</style>
""", unsafe_allow_html=True)

# ===================== РЕЗЕРВНЫЕ ИСТОЧНИКИ ДАННЫХ =====================

EX_SYMBOL_BINANCE = {"btc":"BTCUSDT","eth":"ETHUSDT","sol":"SOLUSDT","bnb":"BNBUSDT","xrp":"XRPUSDT","ada":"ADAUSDT","dot":"DOTUSDT","matic":"MATICUSDT","avax":"AVAXUSDT","doge":"DOGEUSDT"}
EX_SYMBOL_COINBASE = {"btc":"BTC-USD","eth":"ETH-USD","sol":"SOL-USD","bnb":"BNB-USD","xrp":"XRP-USD","ada":"ADA-USD","dot":"DOT-USD","matic":"MATIC-USD","avax":"AVAX-USD","doge":"DOGE-USD"}

def _cg_market_chart(coin_id: str, vs_currency: str, days: int, interval="daily") -> pd.DataFrame:
    url = f"{COINGECKO_BASE}/coins/{coin_id}/market_chart"
    params = {"vs_currency": vs_currency, "days": days, "interval": interval}
    for attempt in range(6):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 200:
            data = r.json()
            prices = data.get("prices", [])
            vols = data.get("total_volumes", [])
            if not prices:
                raise RuntimeError("CG empty")
            dfp = pd.DataFrame(prices, columns=["ts_ms","price"])
            dfp["ts"] = pd.to_datetime(dfp["ts_ms"], unit="ms", utc=True).dt.tz_convert(None)
            dfp = dfp.set_index("ts").drop(columns=["ts_ms"])
            if vols:
                dfv = pd.DataFrame(vols, columns=["ts_ms","volume"])
                dfv["ts"] = pd.to_datetime(dfv["ts_ms"], unit="ms", utc=True).dt.tz_convert(None)
                dfv = dfv.set_index("ts").drop(columns=["ts_ms"])
                df = dfp.join(dfv, how="left")
            else:
                df = dfp; df["volume"] = np.nan
            return df.resample("1D").last().dropna()
        if r.status_code == 429:
            time.sleep(3 + attempt*3); continue
        time.sleep(1 + attempt)
    raise RuntimeError("CG failed")

def _binance_klines(symbol: str, limit: int=1000) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol, "interval":"1d", "limit": min(limit, 1000)}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    arr = r.json()
    if not arr: raise RuntimeError("Binance empty")
    df = pd.DataFrame(arr, columns=[
        "open_time","open","high","low","close","volume",
        "_1","_2","_3","_4","_5","_6"
    ])
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms")
    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("ts")[["open","high","low","close","volume"]]
    return df

def _coinbase_candles(product: str, limit_days: int=365) -> pd.DataFrame:
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    params = {"granularity":86400}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    arr = r.json()
    if not arr: raise RuntimeError("CB empty")
    df = pd.DataFrame(arr, columns=["time","low","high","open","close","volume"])
    df["ts"] = pd.to_datetime(df["time"], unit="s")
    df = df.sort_values("ts").set_index("ts")[["open","high","low","close","volume"]]
    return df.tail(limit_days)

@st.cache_data(show_spinner=False, ttl=900)
def get_market_chart_resilient(coin_sym: str, vs_currency: str, days: int) -> pd.DataFrame:
    # 1) CoinGecko
    try:
        coin_id = SYMBOL_TO_ID[coin_sym]
        df = _cg_market_chart(coin_id, vs_currency, days)
        st.session_state[f"last_price_series::{coin_sym}::{vs_currency}"] = df.copy()
        return df
    except Exception:
        pass
    # 2) Binance (USDT)
    try:
        sym = EX_SYMBOL_BINANCE[coin_sym]
        df = _binance_klines(sym, limit=min(days+5, 1000))
        out = pd.DataFrame({"price": df["close"], "volume": df["volume"]})
        out = out.resample("1D").last().dropna().tail(days)
        st.session_state[f"last_price_series::{coin_sym}::{vs_currency}"] = out.copy()
        return out
    except Exception:
        pass
    # 3) Coinbase (USD)
    try:
        prod = EX_SYMBOL_COINBASE[coin_sym]
        df = _coinbase_candles(prod, limit_days=days+5)
        out = pd.DataFrame({"price": df["close"], "volume": df["volume"]})
        out = out.resample("1D").last().dropna().tail(days)
        st.session_state[f"last_price_series::{coin_sym}::{vs_currency}"] = out.copy()
        return out
    except Exception:
        pass
    # 4) кэш
    cache_key = f"last_price_series::{coin_sym}::{vs_currency}"
    if cache_key in st.session_state:
        return st.session_state[cache_key].copy().tail(days)
    # 5) синтетика
    rng = pd.date_range(pd.Timestamp.today().normalize()-pd.Timedelta(days=days-1), periods=days, freq="D")
    price = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, size=len(rng))))
    vol = np.abs(np.random.normal(1e6, 2e5, size=len(rng)))
    st.warning("Источники недоступны, показана синтетика.")
    return pd.DataFrame({"price": price, "volume": vol}, index=rng)

@st.cache_data(show_spinner=False, ttl=900)
def get_ohlcv_resilient(coin_sym: str, vs_currency: str, days: int) -> pd.DataFrame:
    # 1) CoinGecko (строим OHLC из market_chart)
    try:
        df = _cg_market_chart(SYMBOL_TO_ID[coin_sym], vs_currency, days*2)
        ohlc = df["price"].resample("1D").ohlc()
        vol = df["volume"].resample("1D").sum()
        out = ohlc.join(vol.rename("volume")).dropna().tail(days)
        st.session_state[f"last_ohlcv::{coin_sym}::{vs_currency}"] = out.copy()
        return out
    except Exception:
        pass
    # 2) Binance
    try:
        sym = EX_SYMBOL_BINANCE[coin_sym]
        out = _binance_klines(sym, limit=min(days+5, 1000)).tail(days)
        st.session_state[f"last_ohlcv::{coin_sym}::{vs_currency}"] = out.copy()
        return out
    except Exception:
        pass
    # 3) Coinbase
    try:
        prod = EX_SYMBOL_COINBASE[coin_sym]
        out = _coinbase_candles(prod, limit_days=days+5).tail(days)
        st.session_state[f"last_ohlcv::{coin_sym}::{vs_currency}"] = out.copy()
        return out
    except Exception:
        pass
    # 4) кэш
    cache_key = f"last_ohlcv::{coin_sym}::{vs_currency}"
    if cache_key in st.session_state:
        return st.session_state[cache_key].copy().tail(days)
    # 5) синтетика
    rng = pd.date_range(pd.Timestamp.today().normalize()-pd.Timedelta(days=days-1), periods=days, freq="D")
    base = 100 * np.exp(np.cumsum(np.random.normal(0, 0.01, size=len(rng))))
    open_  = base * (1 + np.random.normal(0, 0.002, size=len(rng)))
    close = base
    high  = np.maximum(open_, close) * (1 + np.abs(np.random.normal(0, 0.003, size=len(rng))))
    low   = np.minimum(open_, close) * (1 - np.abs(np.random.normal(0, 0.003, size=len(rng))))
    vol   = np.abs(np.random.normal(1e6, 2e5, size=len(rng)))
    st.warning("Источники недоступны (OHLCV), показана синтетика.")
    return pd.DataFrame({"open":open_,"high":high,"low":low,"close":close,"volume":vol}, index=rng)

# ===================== Индикаторы и утилиты =====================
def atr(ohlcv: pd.DataFrame, n: int = 14) -> pd.Series:
    high, low, close = ohlcv["high"], ohlcv["low"], ohlcv["close"]
    prev_close = close.shift(1)
    tr = pd.concat([high-low, (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(span=n, adjust=False).mean().rename("atr")

def donchian(ohlcv: pd.DataFrame, n: int = 20):
    high = ohlcv["high"].rolling(n).max()
    low = ohlcv["low"].rolling(n).min()
    return high.rename("donch_high"), low.rename("donch_low")

def ema(series: pd.Series, n: int):
    return series.ewm(span=n, adjust=False).mean()

def rule_signals(ohlcv: pd.DataFrame, ema_fast=12, ema_slow=26, donch_n=20):
    close = ohlcv["close"]
    sig_ema = ema(close, ema_fast) > ema(close, ema_slow)
    d_high, _ = donchian(ohlcv, donch_n)
    sig_don = close > d_high.shift(1)
    return (sig_ema & sig_don).astype(int).rename("rule_long")

def backtest_rule(ohlcv: pd.DataFrame, signal: pd.Series, fee_bps: float = 5.0,
                  vol_target: float = 0.02, atr_n:int=14, atr_mult:float=2.0):
    a = atr(ohlcv, atr_n)
    price = ohlcv["close"]
    ret = price.pct_change().fillna(0)
    unit_risk = (a * atr_mult) / price
    size = (vol_target / unit_risk).clip(lower=0.0, upper=1.0).fillna(0.0)
    pos = (signal.shift(1).fillna(0) * size).rename("size")
    strat_ret = ret * pos
    turns = signal.diff().abs().fillna(0).astype(bool)
    fees = turns.replace({True: fee_bps/10000.0, False: 0.0}).astype(float)
    strat_ret = strat_ret - fees
    out = pd.DataFrame({
        "close": price, "ret": ret, "pos": pos, "signal": signal,
        "strat_ret": strat_ret, "equity": (1+strat_ret).cumprod(),
        "bench": (1+ret).cumprod()
    })
    out["drawdown"] = out["equity"]/out["equity"].cummax()-1.0
    return out

def ensemble_signals(ml_long: pd.Series, rule_long: pd.Series):
    ml_s = ml_long.reindex(rule_long.index).fillna(0).astype(int)
    r_s = rule_long.fillna(0).astype(int)
    ens = ((ml_s + r_s) >= 1).astype(int)  # OR voting
    return ens.rename("ensemble_long")

# ===================== Фичи, ML, Backtest, Forecast =====================
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ret1"] = df["price"].pct_change()
    df["ret5"] = df["price"].pct_change(5)
    df["vol20"] = df["ret1"].rolling(20).std()
    df["ema20"] = df["price"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["price"].ewm(span=50, adjust=False).mean()
    df["ema_gap"] = (df["ema20"] - df["ema50"]) / df["price"]
    delta = df["price"].diff()
    up = delta.clip(lower=0); down = -1*delta.clip(upper=0)
    roll_up = up.ewm(alpha=1/14, adjust=False).mean(); roll_dn = down.ewm(alpha=1/14, adjust=False).mean()
    rs = roll_up / roll_dn.replace(0, np.nan)
    df["rsi14"] = 100 - (100 / (1 + rs))
    df["y"] = (df["price"].shift(-1) > df["price"]).astype(int)
    df["ret_fwd1"] = df["price"].pct_change().shift(-1)
    return df.dropna()

def train_classifier(feats: pd.DataFrame):
    X = feats[["ret1","ret5","vol20","ema_gap","rsi14"]]
    y = feats["y"]
    split = int(len(X)*0.7) if len(X) > 20 else max(len(X)//2, 1)
    Xtr, Xte = X.iloc[:split], X.iloc[split:]
    ytr, yte = y.iloc[:split], y.iloc[split:]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
    pipe.fit(Xtr, ytr)
    metrics = {"n_train":len(Xtr),"n_test":len(Xte)}
    if len(Xte):
        pred = pipe.predict(Xte)
        metrics.update({
            "accuracy": float(accuracy_score(yte, pred)),
            "precision": float(precision_score(yte, pred, zero_division=0)),
            "recall": float(recall_score(yte, pred, zero_division=0)),
            "f1": float(f1_score(yte, pred, zero_division=0)),
        })
    else:
        metrics.update({"accuracy":np.nan,"precision":np.nan,"recall":np.nan,"f1":np.nan})
    return pipe, metrics

def backtest(feats: pd.DataFrame, model: Pipeline, th: float=0.55, fee_bps: float=5.0) -> pd.DataFrame:
    X = feats[["ret1","ret5","vol20","ema_gap","rsi14"]]
    proba = pd.Series(model.predict_proba(X)[:,1], index=feats.index, name="proba")
    signal = (proba >= th).astype(int)
    price = feats["price"]
    ret = price.pct_change().fillna(0.0)
    strat_ret = ret * signal.shift(1).fillna(0)
    turns = signal.diff().abs().fillna(0).astype(bool)
    fees = turns.replace({True: fee_bps/10000.0, False: 0.0}).astype(float)
    strat_ret = strat_ret - fees
    out = pd.DataFrame({
        "price": price, "ret": ret, "proba": proba, "signal": signal,
        "strat_ret": strat_ret, "equity": (1+strat_ret).cumprod(), "bench": (1+ret).cumprod(),
    })
    out["drawdown"] = out["equity"] / out["equity"].cummax() - 1.0
    return out

def kpi(bt: pd.DataFrame) -> Dict[str,float]:
    if bt.empty: return {"return_total":0.0,"max_dd":0.0,"sharpe":0.0}
    eq = bt["equity"].dropna()
    total = float(eq.iloc[-1]-1)
    dd = float(bt["drawdown"].min())
    daily = float(bt["strat_ret"].mean())
    vol = float(bt["strat_ret"].std())
    shp = (daily/vol*np.sqrt(365)) if vol>0 else 0.0
    return {"return_total": total, "max_dd": dd, "sharpe": shp}

def prepare_regression(feats: pd.DataFrame, lag: int = 5):
    df = feats.copy()
    r = df["ret1"]
    for i in range(1, lag+1):
        df[f"lag{i}"] = r.shift(i)
    df["target"] = r.shift(-1)
    df = df.dropna()
    X = df[[f"lag{i}" for i in range(1, lag+1)]]
    y = df["target"]
    return X, y, df.index

def forecast_next_returns(feats: pd.DataFrame, steps: int = 3, lag: int = 5):
    X, y, _ = prepare_regression(feats, lag=lag)
    if len(X) < 20:
        return [0.0]*steps, np.nan
    model = Ridge(alpha=1.0)
    model.fit(X, y)
    mae = float(mean_absolute_error(y, model.predict(X)))
    last_series = list(feats["ret1"].tail(lag).values)
    preds = []
    for _ in range(steps):
        x = np.array(last_series[-lag:]).reshape(1, -1)
        yhat = float(model.predict(x)[0])
        preds.append(yhat)
        last_series.append(yhat)
    return preds, mae

# ===================== Sidebar =====================
st.sidebar.title("Настройки")
coins = st.sidebar.multiselect(
    "Монеты", list(SYMBOL_TO_ID.keys()), default=["btc","eth","sol"],
    help="Что анализируем. Можно выбрать несколько монет."
)
vs = st.sidebar.selectbox(
    "Пара", ["usd","eur"], index=0,
    help="В какой валюте строить графики и рассчитывать метрики."
)
days = st.sidebar.slider(
    "Дней истории", 120, 1460, 365, step=15,
    help="Сколько дней данных использовать для графиков и моделей."
)
th = st.sidebar.slider(
    "Порог вероятности (long)", 0.50, 0.70, 0.55, 0.01,
    help="Если вероятность роста (ML) ≥ порога — открываем LONG."
)
fee = st.sidebar.number_input(
    "Комиссия, bps", min_value=0.0, value=5.0, step=0.5,
    help="Комиссия на сделку в базисных пунктах (1 bps = 0.01%)."
)

# ===================== Hero =====================
st.markdown("""
<div class="hero">
  <h1 style="margin:0 0 6px 0; font-weight:800;">AutoTrader v2 — Frosted Intelligence</h1>
  <p style="margin:0; color:var(--dim)">AI • Backtesting • Signals • 3-day Forecast</p>
</div>
""", unsafe_allow_html=True)

with st.expander("Короткая инструкция", expanded=False):
    st.markdown("""
**Dashboard** — текущая цена и объём, быстрые KPI.  
**Candles** — свечной график OHLC + объём.  
**ML Backtest** — стратегия на основе логистической регрессии (вероятность роста).  
**Strategy Designer** — правило EMA-пересечение + пробой Дончиана, размер позиции по ATR.  
**Ensemble** — голосование ML и правила (если хотя бы одно «за» — входим).  
**Signals Heatmap** — вероятность роста по каждой монете.  
**AI Forecast (3d)** — простой регрессионный прогноз на 3 дня.  
**Walk-forward** — катящееся переобучение и метрики по фолдам.
""")

# ===================== Tabs =====================
tab_dash, tab_candles, tab_backtest, tab_strategy, tab_ensemble, tab_signals, tab_forecast, tab_walk = st.tabs(
    ["Dashboard", "Candles", "ML Backtest", "Strategy Designer", "Ensemble", "Signals Heatmap", "AI Forecast (3d)", "Walk-forward"]
)

with tab_dash:
    st.subheader("Price & Volume")
    if not coins:
        st.info("Выберите хотя бы одну монету в сайдбаре.")
    else:
        c1,c2,c3,c4 = st.columns(4)
        for i, coin in enumerate(coins[:4]):
            try:
                base = get_market_chart_resilient(coin, vs, days)
                price = float(base["price"].iloc[-1])
                chg = float((base["price"].iloc[-1]/base["price"].iloc[0]-1)*100)
                c = [c1,c2,c3,c4][i]
                c.markdown(f"<div class='card'><div class='metric'>{price:,.2f} {vs.upper()}</div><div class='metric-sub'>{coin.upper()} · {chg:+.2f}%</div></div>", unsafe_allow_html=True)
            except Exception as e:
                st.warning(f"{coin}: {e}")
        try:
            main_coin = coins[0]
            base = get_market_chart_resilient(main_coin, vs, days)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.75,0.25])
            fig.add_trace(go.Scatter(x=base.index, y=base["price"], name=f"{main_coin.upper()} Price", mode="lines"), row=1,col=1)
            fig.add_trace(go.Bar(x=base.index, y=base["volume"], name="Volume", opacity=0.5), row=2,col=1)
            fig.update_layout(height=520, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                              font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified")
            fig.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); fig.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
            st.plotly_chart(fig, use_container_width=True, theme=None)
        except Exception as e:
            st.warning(f"{coins[0]}: {e}")

with tab_candles:
    st.subheader("OHLC Свечи + Объём")
    if not coins:
        st.info("Выберите монеты.")
    else:
        c = coins[0]
        with st.spinner("Загрузка OHLCV..."):
            ohlcv = get_ohlcv_resilient(c, vs, days)
        figc = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.75,0.25])
        figc.add_trace(go.Candlestick(x=ohlcv.index, open=ohlcv["open"], high=ohlcv["high"], low=ohlcv["low"], close=ohlcv["close"],
                                      name="OHLC", increasing_line_color="#2ecc71", decreasing_line_color="#e74c3c",
                                      increasing_fillcolor="rgba(46,204,113,0.6)", decreasing_fillcolor="rgba(231,76,60,0.6)"), row=1, col=1)
        figc.add_trace(go.Bar(x=ohlcv.index, y=ohlcv["volume"], name="Volume", marker=dict(opacity=0.5)), row=2, col=1)
        figc.update_layout(height=560, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified")
        figc.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); figc.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(figc, use_container_width=True, theme=None)

with tab_backtest:
    st.subheader("ML Backtest — Logistic Regression")
    if not coins:
        st.info("Выберите монеты.")
    else:
        coin = coins[0]
        with st.spinner("Подготовка данных и обучение..."):
            feats = build_features(get_market_chart_resilient(coin, vs, days))
            clf, m = train_classifier(feats)
            bt = backtest(feats, clf, th=th, fee_bps=fee)
            K = kpi(bt)
        k1,k2,k3,k4 = st.columns(4)
        k1.markdown(f"<div class='card'><div class='metric'>{(m.get('accuracy') or 0)*100:.1f}%</div><div class='metric-sub'>Accuracy</div></div>", unsafe_allow_html=True)
        k2.markdown(f"<div class='card'><div class='metric'>{K.get('sharpe',0):.2f}</div><div class='metric-sub'>Sharpe</div></div>", unsafe_allow_html=True)
        k3.markdown(f"<div class='card'><div class='metric'>{K.get('return_total',0)*100:.1f}%</div><div class='metric-sub'>Доходность</div></div>", unsafe_allow_html=True)
        k4.markdown(f"<div class='card'><div class='metric'>{m.get('n_train',0)} / {m.get('n_test',0)}</div><div class='metric-sub'>Train / Test</div></div>", unsafe_allow_html=True)

        st.markdown("#### Equity vs Benchmark")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=bt.index, y=bt["equity"], name="Strategy", mode="lines"))
        fig2.add_trace(go.Scatter(x=bt.index, y=bt["bench"], name="Buy & Hold", mode="lines"))
        fig2.update_layout(height=360, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified")
        fig2.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); fig2.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig2, use_container_width=True, theme=None)

        st.markdown("#### Просадки")
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=bt.index, y=bt["drawdown"], name="Drawdown", mode="lines", fill="tozeroy"))
        fig3.update_layout(height=240, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified", yaxis_tickformat=".0%")
        fig3.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); fig3.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(fig3, use_container_width=True, theme=None)

        st.download_button("Скачать backtest.csv", bt.to_csv().encode("utf-8"), "backtest.csv", "text/csv")

with tab_strategy:
    st.subheader("Strategy Designer — EMA Cross + Donchian + ATR sizing")
    if not coins:
        st.info("Выберите монеты.")
    else:
        c = coins[0]
        ema_fast = st.number_input("EMA fast", 5, 50, 12, 1,
            help="Быстрая экспоненциальная средняя. Чем меньше, тем реактивнее сигнал.")
        ema_slow = st.number_input("EMA slow", 10, 200, 26, 1,
            help="Медленная EMA. Сигнал BUY, когда EMA fast выше EMA slow.")
        don_n = st.number_input("Donchian window", 10, 120, 20, 1,
            help="Окно канала Дончиана. BUY при пробое верхней границы.")
        atr_n = st.number_input("ATR window", 5, 50, 14, 1,
            help="Окно расчёта ATR — индикатор среднего истинного диапазона (волатильность).")
        atr_mult = st.slider("ATR multiplier (sizing)", 0.5, 5.0, 2.0, 0.1,
            help="Во сколько ATR считаем риск на сделку. Чем больше множитель — тем меньше позиция.")
        vol_target = st.slider("Volatility target per trade", 0.005, 0.05, 0.02, 0.005,
            help="Целевой риск на сделку (доля депозита). 0.02 = 2%.")

        with st.spinner("Готовим OHLCV и сигналы..."):
            ohlcv = get_ohlcv_resilient(c, vs, days)
            rule = rule_signals(ohlcv, ema_fast=ema_fast, ema_slow=ema_slow, donch_n=don_n)
            bt_rule = backtest_rule(ohlcv, rule, fee_bps=fee, vol_target=vol_target, atr_n=atr_n, atr_mult=atr_mult)

        st.caption("Логика: BUY если EMA_fast > EMA_slow и цена пробила верх Donchian. Размер позиции снижаем при высокой волатильности (ATR).")

        k1,k2,k3 = st.columns(3)
        k1.markdown(f"<div class='card'><div class='metric'>{(bt_rule['equity'].iloc[-1]-1)*100:.1f}%</div><div class='metric-sub'>Доходность</div></div>", unsafe_allow_html=True)
        k2.markdown(f"<div class='card'><div class='metric'>{bt_rule['drawdown'].min():.2%}</div><div class='metric-sub'>Макс. просадка</div></div>", unsafe_allow_html=True)
        k3.markdown(f"<div class='card'><div class='metric'>{bt_rule['pos'].abs().mean():.2f}</div><div class='metric-sub'>Средний размер позиции</div></div>", unsafe_allow_html=True)

        figS = go.Figure()
        figS.add_trace(go.Scatter(x=bt_rule.index, y=bt_rule['equity'], name="Strategy", mode="lines"))
        figS.add_trace(go.Scatter(x=bt_rule.index, y=bt_rule['bench'], name="Buy & Hold", mode="lines", line=dict(dash="dot")))
        figS.update_layout(height=360, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified")
        figS.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); figS.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(figS, use_container_width=True, theme=None)

with tab_ensemble:
    st.subheader("Ensemble — Голосование ML + Правило")
    if not coins:
        st.info("Выберите монеты.")
    else:
        c = coins[0]
        feats = build_features(get_market_chart_resilient(c, vs, days))
        clf, _ = train_classifier(feats)
        bt_ml = backtest(feats, clf, th=th, fee_bps=fee)
        ohlcv = get_ohlcv_resilient(c, vs, days)
        rule = rule_signals(ohlcv)
        ens = ensemble_signals(bt_ml['signal'], rule.reindex(bt_ml.index))

        price = feats['price'].reindex(ens.index).ffill()
        ret = price.pct_change().fillna(0.0)
        strat_ret = ret * ens.shift(1).fillna(0)
        eq = (1+strat_ret).cumprod()
        bench = (1+ret).cumprod()
        figE = go.Figure()
        figE.add_trace(go.Scatter(x=eq.index, y=eq, name="Ensemble", mode="lines"))
        figE.add_trace(go.Scatter(x=bt_ml.index, y=bt_ml['equity'], name="ML", mode="lines", line=dict(dash="dot")))
        figE.add_trace(go.Scatter(x=bt_ml.index, y=bt_ml['bench'], name="Buy & Hold", mode="lines", line=dict(dash="dash")))
        figE.update_layout(height=360, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified")
        figE.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); figE.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(figE, use_container_width=True, theme=None)

with tab_signals:
    st.subheader("Signals Heatmap")
    if not coins:
        st.info("Выберите монеты.")
    else:
        rows = []
        for c in coins:
            try:
                feats = build_features(get_market_chart_resilient(c, vs, days))
                clf, _ = train_classifier(feats)
                X = feats[["ret1","ret5","vol20","ema_gap","rsi14"]]
                proba = float(clf.predict_proba(X.iloc[[-1]])[:,1][0])
                rows.append({"coin": c.upper(), "prob_up": proba})
            except Exception:
                rows.append({"coin": c.upper(), "prob_up": np.nan})
        heat = pd.DataFrame(rows).set_index("coin")
        vals = heat["prob_up"].fillna(0.0).values.reshape(-1,1)
        hm = go.Figure(data=go.Heatmap(
            z=vals, x=["P(up)"], y=heat.index.tolist(), zmin=0, zmax=1,
            colorscale="Viridis", colorbar=dict(tickformat=".0%")
        ))
        for yi, coin in enumerate(heat.index.tolist()):
            val = float(vals[yi][0])
            hm.add_annotation(x="P(up)", y=coin, text=f"{val:.2%}", showarrow=False, font=dict(color="#f5f6f8", size=12))
        hm.update_layout(height=280 + 24*len(heat), plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                         font=dict(color="#f5f6f8", family="Manrope"))
        st.plotly_chart(hm, use_container_width=True, theme=None)

        th_view = heat.copy()
        th_view["signal"] = np.where(th_view["prob_up"] >= th, "LONG", "FLAT")
        st.dataframe(th_view.rename(columns={"prob_up":"P(up)"}), use_container_width=True)

with tab_forecast:
    st.subheader("AI Forecast — 3 дня вперёд (Ridge, лаги возвратов)")
    if not coins:
        st.info("Выберите монеты.")
    else:
        coin = coins[0]
        feats = build_features(get_market_chart_resilient(coin, vs, days))
        preds, mae = forecast_next_returns(feats, steps=3, lag=5)
        st.caption(f"Средняя абсолютная ошибка (in-sample MAE): {mae:.4f}")
        last_price = float(feats['price'].iloc[-1])
        path = [last_price]
        for r_ in preds:
            path.append(path[-1]*(1+r_))
        proj_idx = pd.date_range(feats.index[-1], periods=4, freq="D")
        proj = pd.Series(path, index=proj_idx)

        figf = go.Figure()
        figf.add_trace(go.Scatter(x=feats.index[-120:], y=feats["price"].tail(120), name="История", mode="lines"))
        figf.add_trace(go.Scatter(x=proj.index, y=proj.values, name="Прогноз (3д)", mode="lines+markers"))
        figf.update_layout(height=360, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                           font=dict(color="#f5f6f8", family="Manrope"), hovermode="x unified")
        figf.update_xaxes(gridcolor="rgba(255,255,255,0.08)"); figf.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
        st.plotly_chart(figf, use_container_width=True, theme=None)

        out_df = pd.DataFrame({"date": proj.index.strftime("%Y-%m-%d"), "price": proj.values, "ret": [np.nan]+preds})
        st.download_button("Скачать forecast.csv", out_df.to_csv(index=False).encode("utf-8"), "forecast_3d.csv", "text/csv")

with tab_walk:
    st.subheader("Walk-forward — катящееся переобучение")
    if not coins:
        st.info("Выберите монеты.")
    else:
        c = coins[0]
        feats = build_features(get_market_chart_resilient(c, vs, days))
        window = st.slider("Окно обучения (дней)", 120, 720, 240, 30)
        test = st.slider("Окно теста (дней)", 15, 120, 60, 15)
        with st.spinner("Считаем фолды..."):
            # упрощённый walk-forward: обучаемся на скользящем окне, тестируем на следующем участке
            rows = []
            start = window
            while start + test <= len(feats):
                train_idx = slice(start-window, start)
                test_idx = slice(start, start+test)
                Xtr = feats.iloc[train_idx][["ret1","ret5","vol20","ema_gap","rsi14"]]
                ytr = feats.iloc[train_idx]["y"]
                Xte = feats.iloc[test_idx][["ret1","ret5","vol20","ema_gap","rsi14"]]
                yte = feats.iloc[test_idx]["y"]
                pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))])
                pipe.fit(Xtr, ytr)
                proba = pipe.predict_proba(Xte)[:,1]
                pred = (proba >= th).astype(int)
                rows.append({
                    "fold_train": f"{feats.index[train_idx][0].date()}→{feats.index[train_idx][-1].date()}",
                    "fold_test": f"{feats.index[test_idx][0].date()}→{feats.index[test_idx][-1].date()}",
                    "accuracy": accuracy_score(yte, pred),
                    "precision": precision_score(yte, pred, zero_division=0),
                    "recall": recall_score(yte, pred, zero_division=0),
                    "f1": f1_score(yte, pred, zero_division=0),
                    "n_train": len(Xtr), "n_test": len(Xte)
                })
                start += test
            report = pd.DataFrame(rows)
        st.dataframe(report, use_container_width=True)
        if not report.empty:
            figW = go.Figure()
            figW.add_trace(go.Bar(x=report['fold_test'], y=report['accuracy'], name="Accuracy"))
            figW.update_layout(height=320, plot_bgcolor="rgba(255,255,255,0.03)", paper_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="#f5f6f8", family="Manrope"))
            st.plotly_chart(figW, use_container_width=True, theme=None)
