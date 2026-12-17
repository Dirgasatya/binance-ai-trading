import os, time, json
from datetime import datetime, timezone

import ccxt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report

st.set_page_config(page_title="Binance AI Prediction Engine", page_icon="🧠", layout="wide")
st.title("🧠 Binance AI Prediction Engine v2.0")
st.caption("Scalping research • 15m / 30m / 60m forecast • Semi-automatic • No order execution")

st.warning(
    "Research prototype. Uses public Binance USD-M Futures market data only. "
    "It does not place orders. Model confidence is not a guaranteed win probability. "
    "Backtest and paper trade before risking capital."
)

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
HORIZONS = {"15M": 1, "30M": 2, "60M": 4}
CLASSES = np.array([-1, 0, 1])
CLASS_NAMES = {-1: "SHORT", 0: "NEUTRAL", 1: "LONG"}

FEATURES = [
    "ret_1", "ret_2", "ret_4", "ret_8",
    "ema_gap_9_21", "ema_gap_21_50", "rsi_14",
    "macd_hist_pct", "atr_pct", "vol_ratio",
    "range_pct", "body_pct", "trend_4h",
]

def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def make_features(raw):
    df = raw.copy()
    c, h, l, o, v = df.close, df.high, df.low, df.open, df.volume
    e9, e21, e50 = ema(c, 9), ema(c, 21), ema(c, 50)
    macd = ema(c, 12) - ema(c, 26)
    macd_signal = ema(macd, 9)
    tr = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    # Higher-timeframe trend from completed 4-hour bars only.
    h4 = df.set_index("dt").resample("4h").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum")
    ).dropna()
    h4["e20"] = ema(h4.close, 20)
    h4["e50"] = ema(h4.close, 50)
    h4["e200"] = ema(h4.close, 200)
    h4["trend_4h"] = np.where(
        (h4.close > h4.e200) & (h4.e20 > h4.e50), 1,
        np.where((h4.close < h4.e200) & (h4.e20 < h4.e50), -1, 0)
    )
    # Shift one full 4h bar so an unfinished/current 4h candle is never used.
    h4["trend_4h"] = h4["trend_4h"].shift(1)
    trend = h4["trend_4h"].reindex(df.dt, method="ffill").to_numpy()

    f = pd.DataFrame(index=df.index)
    f["ret_1"] = c.pct_change(1)
    f["ret_2"] = c.pct_change(2)
    f["ret_4"] = c.pct_change(4)
    f["ret_8"] = c.pct_change(8)
    f["ema_gap_9_21"] = e9 / e21 - 1
    f["ema_gap_21_50"] = e21 / e50 - 1
    f["rsi_14"] = rsi(c)
    f["macd_hist_pct"] = (macd - macd_signal) / c
    f["atr_pct"] = atr / c
    f["vol_ratio"] = v / v.rolling(20).mean()
    f["range_pct"] = (h - l) / c
    f["body_pct"] = (c - o) / o
    f["trend_4h"] = trend
    return f.replace([np.inf, -np.inf], np.nan)

def make_exchange():
    return ccxt.binanceusdm({
        "enableRateLimit": True,
        "timeout": 20000,
        "options": {"defaultType": "future"},
    })

def active_usdt_perps(exchange):
    markets = exchange.load_markets()
    return sorted([
        s for s, m in markets.items()
        if m.get("active") and m.get("swap") and m.get("linear")
        and m.get("quote") == "USDT" and m.get("settle") == "USDT"
    ])

def top_liquid_symbols(exchange, universe, n):
    tickers = exchange.fetch_tickers(universe)
    ranked = []
    for sym in universe:
        t = tickers.get(sym) or {}
        qv = t.get("quoteVolume")
        if qv is not None:
            ranked.append((float(qv), sym))
    ranked.sort(reverse=True)
    return [s for _, s in ranked[:n]]

def fetch_frame(exchange, symbol, limit=900):
    candles = exchange.fetch_ohlcv(symbol, timeframe="15m", limit=limit)
    if len(candles) < 260:
        return None
    df = pd.DataFrame(candles, columns=["timestamp","open","high","low","close","volume"])
    # Drop the currently forming candle.
    df = df.iloc[:-1].copy()
    df["dt"] = pd.to_datetime(df.timestamp, unit="ms", utc=True)
    return df.reset_index(drop=True)

def make_training_rows(exchange, symbols, threshold, progress_cb=None):
    frames = []
    for i, sym in enumerate(symbols, 1):
        try:
            raw = fetch_frame(exchange, sym)
            if raw is None:
                continue
            feat = make_features(raw)
            part = feat.copy()
            part["timestamp"] = raw["timestamp"].values
            part["symbol"] = sym
            for label, steps in HORIZONS.items():
                future_ret = raw["close"].shift(-steps) / raw["close"] - 1
                y = np.where(future_ret >= threshold, 1,
                    np.where(future_ret <= -threshold, -1, 0))
                part["y_" + label] = y
            part = part.dropna(subset=FEATURES)
            frames.append(part)
        except Exception:
            pass
        if progress_cb:
            progress_cb(i / max(1, len(symbols)), f"Training data: {sym} ({i}/{len(symbols)})")
        time.sleep(0.08)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values("timestamp")

def train_models(data):
    models, reports = {}, {}
    for horizon in HORIZONS:
        ycol = "y_" + horizon
        clean = data.dropna(subset=FEATURES + [ycol]).copy()
        clean = clean.sort_values("timestamp")
        # Chronological holdout: latest 20% is never used for fitting.
        cut = int(len(clean) * 0.80)
        train, test = clean.iloc[:cut], clean.iloc[cut:]
        if len(train) < 300 or len(test) < 50 or train[ycol].nunique() < 2:
            reports[horizon] = {"status": "Data belum cukup / kelas target tidak bervariasi", "rows": len(clean)}
            continue
        model = HistGradientBoostingClassifier(
            max_iter=140, learning_rate=0.06, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42
        )
        model.fit(train[FEATURES], train[ycol].astype(int))
        pred = model.predict(test[FEATURES])
        reports[horizon] = {
            "status": "OK",
            "rows": len(clean),
            "train_rows": len(train),
            "test_rows": len(test),
            "accuracy": float(accuracy_score(test[ycol].astype(int), pred)),
            "balanced_accuracy": float(balanced_accuracy_score(test[ycol].astype(int), pred)),
            "class_distribution": {str(k): int(v) for k, v in test[ycol].value_counts().to_dict().items()},
        }
        models[horizon] = model
    return models, reports

def predict_latest(exchange, symbol, models):
    raw = fetch_frame(exchange, symbol, limit=350)
    if raw is None:
        return None
    f = make_features(raw).dropna(subset=FEATURES)
    if f.empty:
        return None
    x = f.iloc[[-1]][FEATURES]
    row = {"Pair": symbol, "Price": float(raw.close.iloc[-1])}
    for horizon, model in models.items():
        probs = model.predict_proba(x)[0]
        mapping = dict(zip(model.classes_, probs))
        p_short = float(mapping.get(-1, 0))
        p_neutral = float(mapping.get(0, 0))
        p_long = float(mapping.get(1, 0))
        best = max([(-1,p_short),(0,p_neutral),(1,p_long)], key=lambda z:z[1])[0]
        confidence = max(p_short, p_neutral, p_long)
        # Conservative gate: require directional class to beat neutral and threshold confidence.
        signal = CLASS_NAMES[best]
        if best == 0 or confidence < 0.55:
            signal = "WAIT"
        row[horizon + " Signal"] = signal
        row[horizon + " Confidence"] = round(confidence * 100, 1)
        row[horizon + " P(L/S/N)"] = f"{p_long*100:.0f}/{p_short*100:.0f}/{p_neutral*100:.0f}"
    row["RSI 15m"] = round(float(f.rsi_14.iloc[-1]), 1)
    row["4H Trend"] = "Bullish" if f.trend_4h.iloc[-1] == 1 else (
        "Bearish" if f.trend_4h.iloc[-1] == -1 else "Mixed/Unknown"
    )
    return row

with st.sidebar:
    st.header("Pengaturan")
    training_count = st.slider("Koin likuid untuk melatih model", 10, 60, 20, 5)
    scan_count = st.slider("Koin untuk prediksi live", 5, 40, 15, 5)
    threshold_pct = st.slider("Ambang label historis (%)", 0.1, 1.0, 0.3, 0.05)
    min_conf = st.slider("Confidence minimum tampilan (%)", 50, 90, 60, 5)
    st.caption("Ambang label adalah definisi target model, bukan jaminan profit bersih.")

st.subheader("A. Latih Prediction Engine")
st.write("Model dilatih pada pasangan USDT perpetual paling likuid berdasarkan quote volume, bukan seluruh kontrak sekaligus.")
if st.button("🧠 AMBIL DATA & LATIH MODEL", type="primary", use_container_width=True):
    prog = st.progress(0)
    status = st.empty()
    try:
        ex = make_exchange()
        universe = active_usdt_perps(ex)
        symbols = top_liquid_symbols(ex, universe, training_count)
        st.info(f"Universe: {len(universe)} kontrak aktif. Data latihan: {len(symbols)} pasangan paling likuid.")
        data = make_training_rows(
            ex, symbols, threshold_pct/100,
            lambda p, msg: (prog.progress(p), status.text(msg))
        )
        if data.empty:
            st.error("Data latihan kosong. Periksa koneksi atau coba lagi.")
        else:
            models, reports = train_models(data)
            if not models:
                st.error("Belum cukup data untuk melatih model. Coba lebih banyak pasangan atau ulangi nanti.")
            else:
                for h, model in models.items():
                    joblib.dump(model, os.path.join(MODEL_DIR, f"model_{h}.joblib"))
                meta = {
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                    "symbols": symbols,
                    "threshold_pct": threshold_pct,
                    "reports": reports,
                    "features": FEATURES,
                }
                with open(os.path.join(MODEL_DIR, "metadata.json"), "w", encoding="utf-8") as f:
                    json.dump(meta, f, indent=2)
                st.session_state["reports"] = reports
                st.session_state["models_ready"] = list(models.keys())
                st.success(f"Model berhasil dilatih untuk: {', '.join(models.keys())}")
                st.json(reports)
    except Exception as e:
        st.error(f"Proses training gagal: {e}")

meta_path = os.path.join(MODEL_DIR, "metadata.json")
if os.path.exists(meta_path):
    try:
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        st.caption(f"Model terakhir dilatih: {meta.get('trained_at','-')} • Pasangan: {len(meta.get('symbols', []))}")
        if "reports" in meta:
            with st.expander("Lihat hasil validasi historis"):
                st.json(meta["reports"])
    except Exception:
        pass

st.divider()
st.subheader("B. Prediksi Pasar Saat Ini")
st.write("Gunakan model yang sudah dilatih. Prediksi hanya kandidat analisis; keputusan transaksi tetap manual.")
if st.button("🔎 JALANKAN LIVE PREDICTION", use_container_width=True):
    loaded = {}
    for h in HORIZONS:
        path = os.path.join(MODEL_DIR, f"model_{h}.joblib")
        if os.path.exists(path):
            loaded[h] = joblib.load(path)
    if not loaded:
        st.error("Belum ada model. Jalankan training terlebih dahulu.")
    else:
        prog = st.progress(0)
        status = st.empty()
        try:
            ex = make_exchange()
            universe = active_usdt_perps(ex)
            symbols = top_liquid_symbols(ex, universe, scan_count)
            rows = []
            for i, sym in enumerate(symbols, 1):
                status.text(f"Memprediksi {sym} ({i}/{len(symbols)})")
                item = predict_latest(ex, sym, loaded)
                if item:
                    rows.append(item)
                prog.progress(i / len(symbols))
                time.sleep(0.08)
            if rows:
                result = pd.DataFrame(rows)
                st.session_state["predictions"] = result
                st.session_state["prediction_time"] = datetime.now(timezone.utc).isoformat()
            else:
                st.warning("Tidak ada hasil prediksi yang tersedia.")
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

if "predictions" in st.session_state:
    result = st.session_state["predictions"].copy()
    st.caption("Waktu pemindaian: " + st.session_state.get("prediction_time", "-"))
    st.dataframe(result, use_container_width=True, hide_index=True)
    st.download_button(
        "Unduh prediksi CSV",
        result.to_csv(index=False).encode("utf-8"),
        "binance_ai_predictions.csv",
        "text/csv"
    )

st.divider()
st.subheader("C. Cara membaca hasil")
st.markdown("""
- **15M / 30M / 60M Signal** adalah kelas prediksi model: LONG, SHORT, atau WAIT.
- **Confidence** adalah probabilitas kelas tertinggi yang dikeluarkan model, bukan peluang profit terverifikasi.
- **P(L/S/N)** menampilkan probabilitas LONG / SHORT / NEUTRAL.
- **4H Trend** adalah konteks tren dari candle 4 jam yang sudah selesai.
- Model v2 belum mengirim order, menghitung ukuran posisi, atau memantau SL/TP.
""")
st.info(
    "Sebelum dipakai untuk keputusan nyata: lakukan walk-forward backtest yang memasukkan fee, "
    "slippage, funding, spread, dan aturan kontrak. Evaluasi precision LONG/SHORT, expectancy, "
    "drawdown, dan jumlah sampel—jangan hanya melihat accuracy."
)
