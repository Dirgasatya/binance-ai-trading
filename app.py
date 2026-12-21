import io, os, json, time, zipfile
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

st.set_page_config(page_title="Binance Futures AI Research", page_icon="🧠", layout="wide")
st.title("🧠 Binance USD-M Futures AI Research")
st.caption("Historical archive training • 15m / 30m / 60m horizons • Manual decision only")
st.warning("Data training berasal dari arsip resmi Binance Public Data, bukan harga live. Arsip harian tersedia setelah hari berikutnya. Prediksi pada halaman ini memakai candle arsip terakhir yang tersedia; jangan gunakan sebagai sinyal live untuk membuka posisi.")

BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)
HORIZONS = {"15M": 1, "30M": 2, "60M": 4}
FEATURES = ["ret_1", "ret_2", "ret_4", "ret_8", "ema_gap_9_21", "ema_gap_21_50", "rsi_14", "macd_hist_pct", "atr_pct", "vol_ratio", "range_pct", "body_pct", "trend_4h"]
CLASS_NAMES = {-1: "SHORT", 0: "NEUTRAL", 1: "LONG"}
WATCHLIST = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "TRXUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "BCHUSDT", "ETCUSDT", "ATOMUSDT", "NEARUSDT", "APTUSDT", "ARBUSDT", "OPUSDT", "SUIUSDT", "FILUSDT", "INJUSDT", "AAVEUSDT", "UNIUSDT", "1000PEPEUSDT", "WIFUSDT", "SEIUSDT", "TIAUSDT", "FETUSDT", "RENDERUSDT"]


@st.cache_data(ttl=3600, show_spinner=False)
def download_month(symbol, month):
    filename = f"{symbol}-15m-{month}.zip"
    url = f"{BASE}/{symbol}/15m/{filename}"

    headers = {
        "User-Agent": "Mozilla/5.0 BinanceAIResearch/1.0",
        "Accept": "*/*"
    }

    last_error = None

    for attempt in range(3):
        try:
            r = requests.get(
                url,
                headers=headers,
                timeout=(15, 60)
            )

            if r.status_code == 404:
                return None, f"HTTP 404: Arsip tidak ditemukan: {filename}"

            if r.status_code != 200:
                return None, (
                    f"HTTP {r.status_code}: {filename} | "
                    f"{r.text[:200]}"
                )

            if len(r.content) < 100:
                return None, f"File terlalu kecil: {filename}"

            try:
                with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                    csv_names = [
                        n for n in zf.namelist()
                        if n.lower().endswith(".csv")
                    ]

                    if not csv_names:
                        return None, f"CSV tidak ditemukan: {filename}"

                    with zf.open(csv_names[0]) as f:
                        df = pd.read_csv(f, header=None)

            except zipfile.BadZipFile:
                return None, f"File ZIP rusak atau bukan ZIP: {filename}"

            if df.shape[1] < 6:
                return None, f"Format candle tidak sesuai: {filename}"

            df = df.iloc[:, :6].copy()
            df.columns = [
                "timestamp", "open", "high",
                "low", "close", "volume"
            ]

            for c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

            df = (
                df.dropna()
                .drop_duplicates("timestamp")
                .sort_values("timestamp")
            )

            df["dt"] = pd.to_datetime(
                df["timestamp"], unit="ms", utc=True
            )

            return df.reset_index(drop=True), None

        except requests.exceptions.RequestException as e:
            last_error = f"{type(e).__name__}: {str(e)[:250]}"
            time.sleep(2 * (attempt + 1))

        except Exception as e:
            return None, f"{type(e).__name__}: {str(e)[:250]}"

    return None, f"Gagal setelah 3 percobaan: {last_error}"


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()

def rsi(s, n=14):
    d = s.diff(); up = d.clip(lower=0).ewm(alpha=1/n, min_periods=n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1/n, min_periods=n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def make_features(raw):
    df = raw.copy()

    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    e9 = ema(c, 9)
    e21 = ema(c, 21)
    e50 = ema(c, 50)

    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)

    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1/14,
        min_periods=14,
        adjust=False
    ).mean()

    h4 = (
        df.set_index("dt")
        .resample("4h")
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum")
        )
        .dropna()
    )

    h4["e20"] = ema(h4["close"], 20)
    h4["e50"] = ema(h4["close"], 50)
    h4["e200"] = ema(h4["close"], 200)

    trend_values = np.where(
        (h4["close"] > h4["e200"]) &
        (h4["e20"] > h4["e50"]),
        1,
        np.where(
            (h4["close"] < h4["e200"]) &
            (h4["e20"] < h4["e50"]),
            -1,
            0
        )
    )

    h4["trend_4h"] = pd.Series(
        trend_values,
        index=h4.index
    ).astype(float).shift(1)

    trend = h4["trend_4h"].reindex(
        df["dt"], method="ffill"
    ).to_numpy()

    f = pd.DataFrame(index=df.index)

    f["ret_1"] = c.pct_change(1)
    f["ret_2"] = c.pct_change(2)
    f["ret_4"] = c.pct_change(4)
    f["ret_8"] = c.pct_change(8)

    f["ema_gap_9_21"] = e9 / e21 - 1
    f["ema_gap_21_50"] = e21 / e50 - 1
    f["rsi_14"] = rsi(c)
    f["macd_hist_pct"] = (macd - sig) / c
    f["atr_pct"] = atr / c

    f["vol_ratio"] = v / v.rolling(20).mean()
    f["range_pct"] = (h - l) / c
    f["body_pct"] = (c - o) / o
    f["trend_4h"] = trend

    return f.replace([np.inf, -np.inf], np.nan)


def get_months(n):
    now=pd.Timestamp.now(tz="UTC")
    # Monthly archives are safest through the last completed month.
    end=now.to_period("M").to_timestamp().tz_localize("UTC")-pd.Timedelta(days=1)
    return [(end - pd.DateOffset(months=i)).strftime("%Y-%m") for i in reversed(range(n))]


def build_data(symbols, months, threshold, progress):
    frames = []
    tasks = [(s, m) for s in symbols for m in months]
    done = 0
    missing = []

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {
            pool.submit(download_month, s, m): (s, m)
            for s, m in tasks
        }

        for fut in as_completed(futures):
            s, m = futures[fut]
            done += 1

            try:
                df, err = fut.result()

                if df is not None and len(df):
                    feat = make_features(df)
                    part = feat.copy()
                    part["timestamp"] = df["timestamp"].values
                    part["symbol"] = s

                    close_price = df["close"].astype(float)

                    for label, steps in HORIZONS.items():
                        future_ret = close_price.shift(-steps) / close_price - 1
                        part["y_" + label] = np.where(
                            future_ret >= threshold,
                            1,
                            np.where(future_ret <= -threshold, -1, 0)
                        )

                    part = part.dropna(subset=FEATURES)

                    if len(part):
                        frames.append(part)

                elif err:
                    missing.append(f"{s} {m}: {err}")

            except Exception as e:
                missing.append(f"{s} {m}: {type(e).__name__}: {e}")

            progress(
                done / len(tasks),
                f"Mengambil arsip {s} {m} ({done}/{len(tasks)})"
            )

    if not frames:
        return pd.DataFrame(), missing

    data = pd.concat(frames, ignore_index=True)
    data = data.sort_values("timestamp")

    return data, missing



def train_models(data):
    models,reports={},{}
    for horizon in HORIZONS:
        ycol="y_"+horizon; clean=data.dropna(subset=FEATURES+[ycol]).sort_values("timestamp").copy(); cut=int(len(clean)*.8)
        train,test=clean.iloc[:cut],clean.iloc[cut:]
        if len(train)<300 or len(test)<50 or train[ycol].nunique()<2:
            reports[horizon]={"status":"Data belum cukup / kelas target tidak bervariasi","rows":len(clean)}; continue
        model=HistGradientBoostingClassifier(max_iter=120,learning_rate=.06,max_leaf_nodes=15,l2_regularization=1.0,random_state=42)
        model.fit(train[FEATURES],train[ycol].astype(int)); pred=model.predict(test[FEATURES])
        reports[horizon]={"status":"OK","rows":len(clean),"train_rows":len(train),"test_rows":len(test),"accuracy":float(accuracy_score(test[ycol].astype(int),pred)),"balanced_accuracy":float(balanced_accuracy_score(test[ycol].astype(int),pred)),"class_distribution":{str(k):int(v) for k,v in test[ycol].value_counts().to_dict().items()}}
        models[horizon]=model
    return models,reports

with st.sidebar:
    st.header("Pengaturan")
    selected=st.multiselect("Pasangan USD-M Futures",WATCHLIST,default=WATCHLIST[:10])
    months_count=st.slider("Jumlah bulan arsip",2,12,3)
    threshold_pct=st.slider("Ambang label historis (%)",0.1,1.0,0.3,0.05)
    min_conf=st.slider("Confidence minimum tampilan (%)",50,90,60,5)
    st.caption("Daftar pasangan adalah watchlist pilihan. Arsip tidak menyediakan daftar kontrak aktif terkini secara otomatis.")

st.subheader("A. Latih model dari arsip resmi Binance")
st.write("Sumber: Binance Public Data → USD-M Futures → klines → 15m. Arsip bulanan hanya tersedia sampai bulan lengkap terakhir.")
if st.button("🧠 UNDUH ARSIP & LATIH MODEL",type="primary",use_container_width=True):
    if not selected: st.error("Pilih minimal satu pasangan.")
    else:
        bar=st.progress(0); status=st.empty()
        try:
            months=get_months(months_count); st.info("Bulan arsip: "+", ".join(months))
            data,missing=build_data(selected,months,threshold_pct/100,lambda p,msg:(bar.progress(p),status.text(msg)))
            if missing:
                with st.expander(f"Arsip tidak tersedia / gagal ({len(missing)})"):
                    st.write(missing[:30])
            if data.empty: st.error("Tidak ada data arsip yang berhasil diunduh. Periksa koneksi ke data.binance.vision atau pasangan yang dipilih.")
            else:
                models,reports=train_models(data)
                if not models: st.error("Data terkumpul, tetapi belum cukup untuk melatih model."); st.json(reports)
                else:
                    for h,model in models.items(): joblib.dump(model,os.path.join(MODEL_DIR,f"model_{h}.joblib"))
                    meta={"trained_at":datetime.now(timezone.utc).isoformat(),"symbols":selected,"months":months,"source":"Binance Public Data USD-M Futures monthly klines 15m","threshold_pct":threshold_pct,"reports":reports,"features":FEATURES}
                    with open(os.path.join(MODEL_DIR,"metadata.json"),"w",encoding="utf-8") as f: json.dump(meta,f,indent=2)
                    data.to_csv(os.path.join(MODEL_DIR,"latest_archive_training.csv"),index=False)
                    st.session_state["reports"]=reports; st.session_state["models_ready"]=list(models)
                    st.success(f"Model berhasil dilatih: {', '.join(models)} • {len(data):,} baris data")
                    st.json(reports)
        except Exception as e: st.error(f"Training arsip gagal: {type(e).__name__}: {e}")

meta_path=os.path.join(MODEL_DIR,"metadata.json")
if os.path.exists(meta_path):
    try:
        with open(meta_path,encoding="utf-8") as f: meta=json.load(f)
        st.caption(f"Training terakhir: {meta.get('trained_at','-')} • Pasangan: {len(meta.get('symbols',[]))} • Bulan: {', '.join(meta.get('months',[]))}")
        with st.expander("Metadata dan validasi"): st.json(meta)
    except Exception: pass


st.divider()
st.subheader("B. AI TRADING SCANNER")

st.warning(
    "Scanner ini menggunakan candle arsip terakhir, bukan harga live. "
    "Ranking bukan jaminan profit dan belum boleh digunakan sebagai sinyal transaksi nyata."
)

if st.button("🚀 SCAN 10 KOIN SEKARANG", type="primary", use_container_width=True):

    loaded = {}

    for h in HORIZONS:
        model_path = os.path.join(MODEL_DIR, f"model_{h}.joblib")
        if os.path.exists(model_path):
            loaded[h] = joblib.load(model_path)

    csv_path = os.path.join(MODEL_DIR, "latest_archive_training.csv")

    if not loaded:
        st.error("Model belum tersedia. Latih model terlebih dahulu.")

    elif not os.path.exists(csv_path):
        st.error("Data training tidak ditemukan. Jalankan training ulang.")

    else:
        data = pd.read_csv(csv_path)
        results = {h: [] for h in loaded}

        for sym, raw in data.groupby("symbol"):
            raw = raw.sort_values("timestamp").reset_index(drop=True)
            latest = raw.dropna(subset=FEATURES).iloc[-1]
            x = latest[FEATURES].to_frame().T

            for h, model in loaded.items():
                probs = model.predict_proba(x)[0]
                mapping = dict(zip(model.classes_, probs))

                p_short = float(mapping.get(-1, 0))
                p_neutral = float(mapping.get(0, 0))
                p_long = float(mapping.get(1, 0))

                directional_conf = max(p_long, p_short)

                if p_long > p_short:
                    signal = "LONG"
                elif p_short > p_long:
                    signal = "SHORT"
                else:
                    signal = "WAIT"

                if directional_conf < min_conf / 100:
                    signal = "WAIT"

                results[h].append({
                    "Pair": sym,
                    "Signal": signal,
                    "Directional confidence (%)": round(
                        directional_conf * 100, 1
                    ),
                    "P(Long) (%)": round(p_long * 100, 1),
                    "P(Short) (%)": round(p_short * 100, 1),
                    "P(Neutral) (%)": round(p_neutral * 100, 1),
                    "RSI": round(float(latest["rsi_14"]), 1),
                    "Archive time (UTC)": pd.to_datetime(
                        latest["timestamp"], unit="ms", utc=True
                    ).strftime("%Y-%m-%d %H:%M")
                })

        for h, rows in results.items():
            st.markdown(f"### Ranking {h}")

            result_df = pd.DataFrame(rows)

            result_df["Priority"] = result_df["Signal"].map({
                "LONG": 0,
                "SHORT": 0,
                "WAIT": 1
            })

            result_df = result_df.sort_values(
                ["Priority", "Directional confidence (%)"],
                ascending=[True, False]
            ).drop(columns=["Priority"])

            st.dataframe(
                result_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                f"Unduh hasil {h} (CSV)",
                result_df.to_csv(index=False).encode("utf-8"),
                file_name=f"scanner_{h}.csv",
                mime="text/csv",
                key=f"download_{h}"
            )

            actionable = result_df[
                result_df["Signal"].isin(["LONG", "SHORT"])
            ]

            st.caption(
                f"{len(actionable)} pasangan melewati ambang confidence "
                f"untuk {h}. Ini bukan probabilitas profit."
            )

st.markdown("""
- Data historis berasal dari arsip resmi Binance USD-M Futures.
- Arsip harian tersedia keesokan hari; arsip bulanan diperbarui pada Senin pertama bulan berikutnya.
- Sinyal di bagian B adalah prediksi pada snapshot arsip terakhir, bukan harga live.
- Confidence model bukan probabilitas profit yang terverifikasi.
- Aplikasi tidak mengirim order dan tidak meminta API Key Binance.
- Sebelum keputusan nyata, lakukan walk-forward backtest dengan fee, slippage, funding, spread, dan drawdown.
""")


# ===== TES KONEKSI OKX LIVE =====
st.divider()
st.subheader("TES KONEKSI OKX LIVE")

if st.button("TES KONEKSI OKX", type="primary"):
    try:
        url = "https://www.okx.com/api/v5/market/candles"

        response = requests.get(
            url,
            params={
                "instId": "BTC-USDT-SWAP",
                "bar": "15m",
                "limit": "5"
            },
            timeout=20
        )

        result = response.json()

        if response.status_code == 200 and result.get("code") == "0":
            st.success("KONEKSI OKX BERHASIL")

            data = result.get("data", [])

            df_okx = pd.DataFrame(
                data,
                columns=[
                    "Timestamp",
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume",
                    "Volume Currency",
                    "Volume Quote",
                    "Confirm"
                ]
            )

            st.write("Instrumen: BTC-USDT-SWAP")
            st.write("Jumlah candle:", len(df_okx))
            st.dataframe(df_okx, use_container_width=True)

        else:
            st.error("OKX mengembalikan respons gagal")
            st.write(result)

    except Exception as e:
        st.error("Koneksi OKX gagal")
        st.code(str(e))
        
# ===== TES HARGA LIVE 10 KOIN OKX =====
st.divider()
st.subheader("HARGA LIVE 10 KOIN OKX")

if st.button("AMBIL HARGA LIVE 10 KOIN", type="primary"):
    try:
        url = "https://www.okx.com/api/v5/market/tickers"

        response = requests.get(
            url,
            params={"instType": "SWAP"},
            timeout=20
        )

        result = response.json()

        if response.status_code == 200 and result.get("code") == "0":
            symbols = [
                "BTC-USDT-SWAP",
                "ETH-USDT-SWAP",
                "SOL-USDT-SWAP",
                "XRP-USDT-SWAP",
                "DOGE-USDT-SWAP",
                "BNB-USDT-SWAP",
                "ADA-USDT-SWAP",
                "LINK-USDT-SWAP",
                "AVAX-USDT-SWAP",
                "LTC-USDT-SWAP"
            ]

            rows = [
                item for item in result["data"]
                if item["instId"] in symbols
            ]

            if rows:
                df_live = pd.DataFrame(rows)

                df_live = df_live[
                    ["instId", "last", "open24h",
                     "high24h", "low24h", "vol24h", "ts"]
                ]

                df_live.columns = [
                    "Koin", "Harga Terakhir", "Harga Buka 24 Jam",
                    "Tertinggi 24 Jam", "Terendah 24 Jam",
                    "Volume Kontrak", "Waktu Update"
                ]

                st.success(
                    f"Berhasil mengambil harga {len(df_live)} koin"
                )

                st.dataframe(
                    df_live,
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.warning("Pasangan koin belum ditemukan di OKX.")

        else:
            st.error("Gagal mengambil data ticker OKX.")
            st.write(result)

    except Exception as e:
        st.error("Terjadi kesalahan mengambil harga live.")
        st.code(str(e))
        
# ===== OKX LIVE TRADING SCANNER =====
st.divider()
st.subheader("AI TRADING SCANNER - OKX LIVE")

OKX_SYMBOLS = [
    "BTC-USDT-SWAP",
    "ETH-USDT-SWAP",
    "SOL-USDT-SWAP",
    "XRP-USDT-SWAP",
    "DOGE-USDT-SWAP",
    "BNB-USDT-SWAP",
    "ADA-USDT-SWAP",
    "LINK-USDT-SWAP",
    "AVAX-USDT-SWAP",
    "LTC-USDT-SWAP"
]

OKX_TIMEFRAMES = ["15m", "30m", "1H", "4H", "1D"]


def okx_get_candles(symbol, timeframe):
    url = "https://www.okx.com/api/v5/market/candles"

    response = requests.get(
        url,
        params={
            "instId": symbol,
            "bar": timeframe,
            "limit": "100"
        },
        timeout=20
    )

    result = response.json()

    if response.status_code != 200 or result.get("code") != "0":
        raise Exception(result.get("msg", "Gagal mengambil candle OKX"))

    data = result.get("data", [])

    if not data:
        raise Exception("Data candle kosong")

    df = pd.DataFrame(
        data,
        columns=[
            "timestamp", "open", "high", "low",
            "close", "volume", "vol_currency",
            "vol_quote", "confirm"
        ]
    )

    # Hanya gunakan candle yang sudah selesai
    df = df[df["confirm"] == "1"].copy()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = pd.to_numeric(
        df["timestamp"], errors="coerce"
    )

    df = df.dropna(subset=["close"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if len(df) < 30:
        raise Exception("Candle selesai kurang dari 30")

    return df
    
def okx_get_historical_candles(
    symbol,
    timeframe,
    total_candles=1200
):
    url = "https://www.okx.com/api/v5/market/history-candles"

    collected = []
    after = None

    while len(collected) < total_candles:

        remaining = total_candles - len(collected)

        params = {
            "instId": symbol,
            "bar": timeframe,
            "limit": str(min(300, remaining))
        }

        if after is not None:
            params["after"] = after

        response = requests.get(
            url,
            params=params,
            timeout=20
        )

        response.raise_for_status()
        result = response.json()

        if result.get("code") != "0":
            raise Exception(
                result.get("msg", "Gagal mengambil histori OKX")
            )

        data = result.get("data", [])

        if not data:
            break

        collected.extend(data)

        oldest_timestamp = min(
            int(item[0]) for item in data
        )

        if after == str(oldest_timestamp):
            break

        after = str(oldest_timestamp)

        time.sleep(0.12)

    if not collected:
        raise Exception("Data historis OKX kosong")

    df = pd.DataFrame(
        collected,
        columns=[
            "timestamp", "open", "high", "low",
            "close", "volume", "vol_currency",
            "vol_quote", "confirm"
        ]
    )

    df = df[df["confirm"] == "1"].copy()

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["timestamp"] = pd.to_numeric(
        df["timestamp"], errors="coerce"
    )

    df = (
        df.dropna(subset=["timestamp", "close"])
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    return df


def okx_get_top_100_symbols():
    instruments_url = "https://www.okx.com/api/v5/public/instruments"
    
    instruments_response = requests.get(
        instruments_url,
        params={"instType": "SWAP"},
        timeout=20
    )
    instruments_response.raise_for_status()
    instruments_result = instruments_response.json()
    
    if instruments_result.get("code") != "0":
        raise Exception("Gagal mengambil instrumen OKX")
    
    active_symbols = {
        item["instId"]
        for item in instruments_result.get("data", [])
        if item.get("settleCcy") == "USDT"
        and item.get("state") == "live"
    }
    
    tickers_url = "https://www.okx.com/api/v5/market/tickers"
    
    tickers_response = requests.get(
        tickers_url,
        params={"instType": "SWAP"},
        timeout=20
    )
    tickers_response.raise_for_status()
    tickers_result = tickers_response.json()
    
    if tickers_result.get("code") != "0":
        raise Exception("Gagal mengambil ticker OKX")
    
    ranked_coins = []
    
    for item in tickers_result.get("data", []):
        symbol = item.get("instId", "")
    
        if symbol not in active_symbols:
            continue
    
        try:
            price = float(item.get("last", 0))
            volume_base = float(item.get("volCcy24h", 0))
            volume_usdt = price * volume_base
        except (TypeError, ValueError):
            continue
    
        if price > 0 and volume_usdt > 0:
            ranked_coins.append((symbol, volume_usdt))
    
    ranked_coins.sort(
        key=lambda x: x[1],
        reverse=True
    )
    
    return [item[0] for item in ranked_coins[:100]]
    
# ===== ANALISIS PERFORMA BACKTEST =====

def okx_analyze_performance(trades):

    if trades.empty:
        return {
            "Total Transaksi": 0,
            "Transaksi Menang": 0,
            "Transaksi Kalah": 0,
            "Win Rate (%)": 0,
            "Profit Factor": 0,
            "Rata-rata Profit (%)": 0,
            "Rata-rata Loss (%)": 0
        }

    df = trades[
        trades["Status"].isin(["TP", "SL"])
    ].copy()

    profit = pd.to_numeric(
        df["Profit Bersih (%)"],
        errors="coerce"
    ).dropna()

    menang = profit[profit > 0]
    kalah = profit[profit < 0]

    total_profit = menang.sum()
    total_loss = abs(kalah.sum())

    if total_loss > 0:
        profit_factor = total_profit / total_loss
    elif total_profit > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0

    return {
        "Total Transaksi": len(profit),
        "Transaksi Menang": len(menang),
        "Transaksi Kalah": len(kalah),
        "Win Rate (%)": (
            len(menang) / len(profit) * 100
            if len(profit) > 0 else 0
        ),
        "Profit Factor": profit_factor,
        "Rata-rata Profit (%)": (
            menang.mean() if len(menang) > 0 else 0
        ),
        "Rata-rata Loss (%)": (
            kalah.mean() if len(kalah) > 0 else 0
        )
    }
def okx_prepare_backtest_features(df, timeframe):

    df = df.copy()
    df = df.sort_values("timestamp").reset_index(drop=True)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # EMA
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    # RSI 14 - mengikuti scanner LIVE
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    # MACD Histogram
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    # ATR 14
    previous_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    # Volume ratio: dibandingkan 20 candle sebelumnya
    average_volume = volume.shift(1).rolling(20).mean()

    volume_ratio = (
        volume / average_volume.replace(0, np.nan)
    )

    # Momentum: sama dengan scanner LIVE
    momentum_pct = (
        close / close.shift(3) - 1
    ) * 100

    # Poin indikator
    long_points = (
        (ema9 > ema21).astype(int)
        + (rsi > 50).astype(int)
        + (macd_hist > 0).astype(int)
    )

    short_points = (
        (ema9 < ema21).astype(int)
        + (rsi < 50).astype(int)
        + (macd_hist < 0).astype(int)
    )

    direction = np.where(
        long_points == 3,
        "LONG",
        np.where(
            short_points == 3,
            "SHORT",
            "WAIT"
        )
    )

    # Waktu penutupan candle
    timeframe_ms = {
        "15m": 15 * 60 * 1000,
        "30m": 30 * 60 * 1000,
        "1H": 60 * 60 * 1000,
        "4H": 4 * 60 * 60 * 1000,
        "1D": 24 * 60 * 60 * 1000
    }

    df["close_time"] = (
        df["timestamp"] + timeframe_ms[timeframe]
    )

    df["direction"] = direction
    df["long_points"] = long_points
    df["short_points"] = short_points
    df["volume_ratio"] = volume_ratio
    df["momentum_pct"] = momentum_pct
    df["atr"] = atr
    df["rsi"] = rsi

    return df
def okx_merge_backtest_timeframes(dataframes):

    base = dataframes["15m"].copy()
    base = base.sort_values("close_time").reset_index(drop=True)

    base = base.rename(columns={
        "direction": "direction_15m",
        "long_points": "long_points_15m",
        "short_points": "short_points_15m",
        "volume_ratio": "volume_ratio_15m",
        "momentum_pct": "momentum_pct_15m",
        "atr": "atr_15m"
    })

    for timeframe in ["30m", "1H", "4H", "1D"]:

        higher = dataframes[timeframe].copy()

        higher = higher[[
            "close_time",
            "direction",
            "long_points",
            "short_points",
            "volume_ratio",
            "momentum_pct"
        ]].copy()

        higher = higher.rename(columns={
            "direction": f"direction_{timeframe}",
            "long_points": f"long_points_{timeframe}",
            "short_points": f"short_points_{timeframe}",
            "volume_ratio": f"volume_ratio_{timeframe}",
            "momentum_pct": f"momentum_pct_{timeframe}"
        })

        higher = higher.sort_values("close_time")

        base = pd.merge_asof(
            base.sort_values("close_time"),
            higher,
            on="close_time",
            direction="backward"
        )

    return base.reset_index(drop=True)
    # ===== MESIN SINYAL HISTORIS BACKTEST =====

def okx_generate_backtest_signals(merged):

    df = merged.copy()

    timeframes = ["15m", "30m", "1H", "4H", "1D"]

    # HITUNG VOTE LONG DAN SHORT
    df["long_votes"] = sum(
        (df[f"direction_{tf}"] == "LONG").astype(int)
        for tf in timeframes
    )

    df["short_votes"] = sum(
        (df[f"direction_{tf}"] == "SHORT").astype(int)
        for tf in timeframes
    )

    # HITUNG SKOR 5 TIMEFRAME
    long_points = sum(
        df[f"long_points_{tf}"].fillna(0)
        for tf in timeframes
    )

    short_points = sum(
        df[f"short_points_{tf}"].fillna(0)
        for tf in timeframes
    )

    df["long_score"] = (long_points / 15 * 100).round().astype(int)
    df["short_score"] = (short_points / 15 * 100).round().astype(int)

    # KONFIRMASI VOLUME
    df["long_volume"] = sum(
        (
            (df[f"volume_ratio_{tf}"] >= 1.2)
            & (df[f"momentum_pct_{tf}"] > 0)
        ).astype(int)
        for tf in timeframes
    )

    df["short_volume"] = sum(
        (
            (df[f"volume_ratio_{tf}"] >= 1.2)
            & (df[f"momentum_pct_{tf}"] < 0)
        ).astype(int)
        for tf in timeframes
    )

    # KONFIRMASI MOMENTUM
    df["long_momentum"] = sum(
        (df[f"momentum_pct_{tf}"] > 0).astype(int)
        for tf in timeframes
    )

    df["short_momentum"] = sum(
        (df[f"momentum_pct_{tf}"] < 0).astype(int)
        for tf in timeframes
    )

    # FILTER KONFIRMASI ASLI - TIDAK DIUBAH
    long_condition = (
        (df["long_votes"] >= 2)
        & (df["long_score"] >= 67)
        & ((df["long_score"] - df["short_score"]) >= 20)
        & (df["long_volume"] >= 2)
        & (df["long_momentum"] >= 2)
    )

    short_condition = (
        (df["short_votes"] >= 2)
        & (df["short_score"] >= 67)
        & ((df["short_score"] - df["long_score"]) >= 20)
        & (df["short_volume"] >= 2)
        & (df["short_momentum"] >= 2)
    )

    df["Sinyal"] = "WAIT"
    df.loc[long_condition, "Sinyal"] = "LONG"
    df.loc[short_condition, "Sinyal"] = "SHORT"

    # ===== EVALUASI KESEARAHAN TIMEFRAME =====

    df["TF Searah"] = 0

    for tf in timeframes:
        df["TF Searah"] += (
            (df[f"direction_{tf}"] == df["Sinyal"])
            & (df["Sinyal"].isin(["LONG", "SHORT"]))
        ).astype(int)

    # KONFIRMASI TIMEFRAME BESAR
    df["Konfirmasi 4H"] = (
        df["direction_4H"] == df["Sinyal"]
    ) & df["Sinyal"].isin(["LONG", "SHORT"])

    df["Konfirmasi 1D"] = (
        df["direction_1D"] == df["Sinyal"]
    ) & df["Sinyal"].isin(["LONG", "SHORT"])

    # SEMUA TIMEFRAME SEARAH
    df["Semua TF Searah"] = (
        (df["TF Searah"] == 5)
        & df["Sinyal"].isin(["LONG", "SHORT"])
    )

    # KATEGORI KONFIRMASI
    df["Kategori TF"] = "WAIT"

    df.loc[
        (df["Sinyal"].isin(["LONG", "SHORT"]))
        & (df["TF Searah"] >= 4),
        "Kategori TF"
    ] = "KUAT"

    df.loc[
        (df["Sinyal"].isin(["LONG", "SHORT"]))
        & (df["TF Searah"] == 3),
        "Kategori TF"
    ] = "SEDANG"

    df.loc[
        (df["Sinyal"].isin(["LONG", "SHORT"]))
        & (df["TF Searah"] == 2),
        "Kategori TF"
    ] = "MINIMAL"

    return df
    # ===== SIMULASI BACKTEST DENGAN BIAYA TRANSAKSI =====

def okx_simulate_backtest(
    merged,
    target_r=1.5,
    fee_rate=0.0005,
    slippage_rate=0.0002
):

    df = merged.copy().reset_index(drop=True)
    trades = []

    next_index = 0

    for i in range(len(df) - 1):

        if i < next_index:
            continue

        signal = df.loc[i, "Sinyal"]

        if signal not in ["LONG", "SHORT"]:
            continue

        # ENTRY PADA OPEN CANDLE BERIKUTNYA
        entry_index = i + 1
        raw_entry = float(df.loc[entry_index, "open"])
        atr = df.loc[i, "atr_15m"]

        if pd.isna(atr) or atr <= 0 or raw_entry <= 0:
            continue

        # SLIPPAGE ENTRY
        if signal == "LONG":
            entry = raw_entry * (1 + slippage_rate)
        else:
            entry = raw_entry * (1 - slippage_rate)

        # MULTIPLIER ATR BALANCED
        atr_percent = (float(atr) / entry) * 100

        if atr_percent < 0.5:
            multiplier = 2.0
        elif atr_percent <= 1.2:
            multiplier = 1.8
        else:
            multiplier = 2.2

        risk = float(atr) * multiplier

        if signal == "LONG":
            sl = entry - risk
            tp = entry + (risk * target_r)
        else:
            sl = entry + risk
            tp = entry - (risk * target_r)

        exit_price = None
        exit_index = None
        status = "BELUM SELESAI"

        # PERIKSA PERGERAKAN HARGA SETELAH ENTRY
        for j in range(entry_index, len(df)):

            high = float(df.loc[j, "high"])
            low = float(df.loc[j, "low"])

            if signal == "LONG":
                sl_hit = low <= sl
                tp_hit = high >= tp
            else:
                sl_hit = high >= sl
                tp_hit = low <= tp

            # ASUMSI KONSERVATIF: SL DIDAHULUKAN
            if sl_hit:
                raw_exit = sl
                status = "SL"

            elif tp_hit:
                raw_exit = tp
                status = "TP"

            else:
                continue

            # SLIPPAGE EXIT
            if signal == "LONG":
                exit_price = raw_exit * (1 - slippage_rate)
            else:
                exit_price = raw_exit * (1 + slippage_rate)

            exit_index = j
            break

        # HITUNG HASIL TRANSAKSI
        if exit_price is not None:

            if signal == "LONG":
                pnl_percent = (
                    (exit_price - entry) / entry
                ) * 100
            else:
                pnl_percent = (
                    (entry - exit_price) / entry
                ) * 100

            # FEE ENTRY + EXIT
            fee_percent = fee_rate * 2 * 100

            # SLIPPAGE SUDAH DIPERHITUNGKAN
            # DALAM HARGA ENTRY DAN EXIT
            slippage_percent = slippage_rate * 2 * 100

            net_profit = pnl_percent - fee_percent

            next_index = exit_index + 1
            exit_time = df.loc[exit_index, "close_time"]

        else:
            pnl_percent = None
            fee_percent = None
            slippage_percent = None
            net_profit = None
            exit_time = None

        trades.append({
            "Sinyal": signal,
            "Waktu Sinyal": df.loc[i, "close_time"],
            "Waktu Entry": df.loc[entry_index, "timestamp"],
            "Harga Entry": entry,
            "Stop Loss": sl,
            "Take Profit": tp,
            "Target R": target_r,
            "Harga Exit": exit_price,
            "Waktu Exit": exit_time,
            "Status": status,
            "Profit Kotor (%)": pnl_percent,
            "Fee (%)": fee_percent,
            "Estimasi Slippage (%)": slippage_percent,
            "Profit Bersih (%)": net_profit,

            # DATA EVALUASI TIMEFRAME
            "TF Searah": int(df.loc[i, "TF Searah"]),
            "Konfirmasi 4H": bool(df.loc[i, "Konfirmasi 4H"]),
            "Konfirmasi 1D": bool(df.loc[i, "Konfirmasi 1D"]),
            "Semua TF Searah": bool(df.loc[i, "Semua TF Searah"]),
            "Kategori TF": df.loc[i, "Kategori TF"]
        })

        if exit_price is None:
            break

    return pd.DataFrame(trades)
    # ===== ANALISIS EQUITY CURVE DAN MAXIMUM DRAWDOWN =====

def okx_analyze_equity(trades, initial_balance=100):

    df = trades.copy()

    if df.empty:
        return df, {
            "Saldo Akhir": initial_balance,
            "Total Return (%)": 0,
            "Maximum Drawdown (%)": 0
        }

    df = df[df["Status"].isin(["TP", "SL"])].copy()

    if df.empty:
        return df, {
            "Saldo Akhir": initial_balance,
            "Total Return (%)": 0,
            "Maximum Drawdown (%)": 0
        }

    df["Profit Bersih (%)"] = pd.to_numeric(
        df["Profit Bersih (%)"],
        errors="coerce"
    )

    df = df.dropna(subset=["Profit Bersih (%)"]).copy()

    balance = float(initial_balance)
    equity_values = []

    for profit in df["Profit Bersih (%)"]:
        balance *= (1 + float(profit) / 100)
        equity_values.append(balance)

    df["Saldo"] = equity_values
    df["Puncak Saldo"] = df["Saldo"].cummax().clip(
        lower=initial_balance
    )

    df["Drawdown (%)"] = (
        (df["Saldo"] - df["Puncak Saldo"])
        / df["Puncak Saldo"]
    ) * 100

    saldo_akhir = float(df["Saldo"].iloc[-1])

    total_return = (
        (saldo_akhir / initial_balance) - 1
    ) * 100

    maximum_drawdown = abs(
        float(df["Drawdown (%)"].min())
    )

    metrics = {
        "Saldo Akhir": saldo_akhir,
        "Total Return (%)": total_return,
        "Maximum Drawdown (%)": maximum_drawdown
    }

    return df, metrics
    
def okx_validate_70_30(signals):

    df = signals.copy()

    # URUTKAN DATA BERDASARKAN WAKTU
    df = df.sort_values(
        "close_time"
    ).reset_index(drop=True)

    if len(df) < 100:
        raise Exception(
            "Data tidak cukup untuk validasi 70:30"
        )

    # BAGI DATA SECARA KRONOLOGIS
    batas = int(len(df) * 0.70)

    data_train = df.iloc[:batas].copy()
    data_test = df.iloc[batas:].copy()

    # SIMULASI TP1
    train_tp1 = okx_simulate_backtest(
        data_train,
        target_r=1.5
    )

    test_tp1 = okx_simulate_backtest(
        data_test,
        target_r=1.5
    )

    # SIMULASI TP2
    train_tp2 = okx_simulate_backtest(
        data_train,
        target_r=2.5
    )

    test_tp2 = okx_simulate_backtest(
        data_test,
        target_r=2.5
    )
    
    # ANALISIS EQUITY DAN MDD
    _, equity_train_tp1 = okx_analyze_equity(train_tp1)
    _, equity_test_tp1 = okx_analyze_equity(test_tp1)

    _, equity_train_tp2 = okx_analyze_equity(train_tp2)
    _, equity_test_tp2 = okx_analyze_equity(test_tp2)

    return {
        "Jumlah Data Training": len(data_train),
        "Jumlah Data Validasi": len(data_test),

        "Training TP1": okx_analyze_performance(
            train_tp1
        ),

        "Validasi TP1": okx_analyze_performance(
            test_tp1
        ),

        "Training TP2": okx_analyze_performance(
            train_tp2
        ),

        "Validasi TP2": okx_analyze_performance(
            test_tp2
        ),
        
        "MDD Training TP1": equity_train_tp1["Maximum Drawdown (%)"],
        "MDD Validasi TP1": equity_test_tp1["Maximum Drawdown (%)"],
        "MDD Training TP2": equity_train_tp2["Maximum Drawdown (%)"],
        "MDD Validasi TP2": equity_test_tp2["Maximum Drawdown (%)"],


        "Hasil Training TP1": train_tp1,
        "Hasil Validasi TP1": test_tp1,
        "Hasil Training TP2": train_tp2,
        "Hasil Validasi TP2": test_tp2
    }
def okx_backtest_one_symbol(symbol):

    timeframes = ["15m", "30m", "1H", "4H", "1D"]

    jumlah = {
        "15m": 3000,
        "30m": 3000,
        "1H": 1200,
        "4H": 1200,
        "1D": 1200
    }

    dataframes = {}

    # AMBIL DATA HISTORIS 5 TIMEFRAME
    for timeframe in timeframes:

        df = okx_get_historical_candles(
            symbol,
            timeframe,
            total_candles=jumlah[timeframe]
        )

        if df is None or len(df) < 50:
            raise Exception(
                f"Data {timeframe} tidak mencukupi"
            )

        dataframes[timeframe] = (
            okx_prepare_backtest_features(
                df,
                timeframe
            )
        )

    # GABUNGKAN 5 TIMEFRAME
    merged = okx_merge_backtest_timeframes(
        dataframes
    )

    if merged.empty:
        raise Exception("Data gabungan kosong")

    # BENTUK SINYAL
    signals = okx_generate_backtest_signals(
        merged
    )
    # VALIDASI 70:30
    validasi = okx_validate_70_30(
    signals
    )

    # SIMULASI TP1
    hasil_tp1 = okx_simulate_backtest(
        signals,
        target_r=1.5
    )

    # SIMULASI TP2
    hasil_tp2 = okx_simulate_backtest(
        signals,
        target_r=2.5
    )

    # TAMBAHKAN IDENTITAS KOIN
    hasil_tp1["Koin"] = symbol
    hasil_tp2["Koin"] = symbol

    # ANALISIS PERFORMA
    performa_tp1 = okx_analyze_performance(
        hasil_tp1
    )

    performa_tp2 = okx_analyze_performance(
        hasil_tp2
    )

    return {
    "Koin": symbol,
    "Jumlah Data": len(merged),
    "Jumlah Sinyal": int(
        signals["Sinyal"].isin(
            ["LONG", "SHORT"]
        ).sum()
    ),
    "TP1": performa_tp1,
    "TP2": performa_tp2,
    "Hasil TP1": hasil_tp1,
    "Hasil TP2": hasil_tp2,
    "Validasi 70:30": validasi
}
    
if st.button(
    "JALANKAN BACKTEST 100 KOIN OKX",
    type="primary",
    use_container_width=True
):

    hasil_semua = []
    semua_tp1 = []
    semua_tp2 = []
    koin_gagal = []

    progress = st.progress(0)
    status = st.empty()

    try:
        symbols = okx_get_top_100_symbols()

        if not symbols:
            st.error("Daftar koin OKX kosong.")
            st.stop()

        st.info(
            f"Memulai backtest untuk {len(symbols)} koin."
        )

        for i, symbol in enumerate(symbols):

            status.write(
                f"Menguji {symbol} "
                f"({i + 1}/{len(symbols)})"
            )

            try:
                hasil = okx_backtest_one_symbol(
                    symbol
                )

                hasil_semua.append(hasil)

                if not hasil["Hasil TP1"].empty:
                    semua_tp1.append(
                        hasil["Hasil TP1"]
                    )

                if not hasil["Hasil TP2"].empty:
                    semua_tp2.append(
                        hasil["Hasil TP2"]
                    )

            except Exception as e:
                koin_gagal.append({
                    "Koin": symbol,
                    "Kesalahan": str(e)
                })

            progress.progress(
                (i + 1) / len(symbols)
            )

            time.sleep(0.2)

        # GABUNGKAN SEMUA TRANSAKSI
        gabungan_tp1 = (
            pd.concat(semua_tp1, ignore_index=True)
            if semua_tp1
            else pd.DataFrame()
        )

        gabungan_tp2 = (
            pd.concat(semua_tp2, ignore_index=True)
            if semua_tp2
            else pd.DataFrame()
        )

        # RINGKASAN SETIAP KOIN
        ringkasan = []

        
        
        

        for item in hasil_semua:

            v = item["Validasi 70:30"]

            ringkasan.append({
                "Koin": item["Koin"],
                "Jumlah Data": item["Jumlah Data"],
                "Jumlah Sinyal": item["Jumlah Sinyal"],

                # TP1
                "Transaksi Training TP1": v["Training TP1"]["Total Transaksi"],
                "Transaksi Validasi TP1": v["Validasi TP1"]["Total Transaksi"],
                "PF Training TP1": v["Training TP1"]["Profit Factor"],
                "PF Validasi TP1": v["Validasi TP1"]["Profit Factor"],
                "WR Training TP1": v["Training TP1"]["Win Rate (%)"],
                "WR Validasi TP1": v["Validasi TP1"]["Win Rate (%)"],

                # MDD TP1
                "MDD Training TP1": v["MDD Training TP1"],
                "MDD Validasi TP1": v["MDD Validasi TP1"],

                # TP2
                "Transaksi Training TP2": v["Training TP2"]["Total Transaksi"],
                "Transaksi Validasi TP2": v["Validasi TP2"]["Total Transaksi"],
                "PF Training TP2": v["Training TP2"]["Profit Factor"],
                "PF Validasi TP2": v["Validasi TP2"]["Profit Factor"],
                "WR Training TP2": v["Training TP2"]["Win Rate (%)"],
                "WR Validasi TP2": v["Validasi TP2"]["Win Rate (%)"],

                # MDD TP2
                "MDD Training TP2": v["MDD Training TP2"],
                "MDD Validasi TP2": v["MDD Validasi TP2"]
            })

        df_ringkasan = pd.DataFrame(ringkasan)

        if not df_ringkasan.empty:

            df_ringkasan = df_ringkasan.sort_values(
                "PF Validasi TP2",
                ascending=False
            ).reset_index(drop=True)


        # HASIL KESELURUHAN
        performa_gabungan_tp1 = (
            okx_analyze_performance(gabungan_tp1)
        )

        performa_gabungan_tp2 = (
            okx_analyze_performance(gabungan_tp2)
        )

        progress.empty()
        status.empty()

        st.success(
            f"BACKTEST SELESAI: "
            f"{len(hasil_semua)} berhasil, "
            f"{len(koin_gagal)} gagal."
        )

        st.subheader("PERFORMA KESELURUHAN 100 KOIN")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### TP1 - 1,5R")
            st.json(performa_gabungan_tp1)

        with col2:
            st.markdown("### TP2 - 2,5R")
            st.json(performa_gabungan_tp2)

        st.subheader("PERINGKAT PERFORMA 100 KOIN")

        st.dataframe(
            df_ringkasan,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("SELURUH TRANSAKSI TP1")
        st.dataframe(
            gabungan_tp1,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("SELURUH TRANSAKSI TP2")
        st.dataframe(
            gabungan_tp2,
            use_container_width=True,
            hide_index=True
        )

        if koin_gagal:

            st.subheader("DAFTAR KOIN GAGAL")

            st.dataframe(
                pd.DataFrame(koin_gagal),
                use_container_width=True,
                hide_index=True
            )

    except Exception as e:

        progress.empty()
        status.empty()

        st.error("Backtest 100 koin gagal.")
        st.exception(e)



def okx_get_live_prices(symbols):
    url = "https://www.okx.com/api/v5/market/tickers"

    response = requests.get(
        url,
        params={"instType": "SWAP"},
        timeout=20
    )
    response.raise_for_status()

    result = response.json()

    if result.get("code") != "0":
        raise Exception(result.get("msg", "Gagal mengambil harga live OKX"))

    prices = {}

    for item in result.get("data", []):
        symbol = item.get("instId")

        if symbol in symbols:
            try:
                prices[symbol] = float(item["last"])
            except (TypeError, ValueError, KeyError):
                continue

    return prices


def okx_analyze_candles(df):

    close = df["close"]

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = avg_gain / avg_loss.replace(0, float("nan"))
    rsi = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - signal

    last_price = float(close.iloc[-1])
    last_ema9 = float(ema9.iloc[-1])
    last_ema21 = float(ema21.iloc[-1])
    last_rsi = float(rsi.iloc[-1])
    last_macd = float(macd_hist.iloc[-1])

    # ATR 14
    high = df["high"]
    low = df["low"]
    previous_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - previous_close).abs()
    tr3 = (low - previous_close).abs()

    true_range = pd.concat(
        [tr1, tr2, tr3], axis=1
    ).max(axis=1)

    atr = true_range.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    last_atr = float(atr.iloc[-1])

    # Volume
    avg_volume = df["volume"].iloc[-21:-1].mean()
    current_volume = float(df["volume"].iloc[-1])

    volume_ratio = (
        current_volume / avg_volume
        if avg_volume > 0 else 0
    )

    # Momentum utama
    momentum_pct = (
        (float(close.iloc[-1]) / float(close.iloc[-4]) - 1) * 100
    )

    # =================================
    # MOMENTUM EARLY DETECTION
    # =================================

    previous_ema9 = float(ema9.iloc[-2])
    previous_rsi = float(rsi.iloc[-2])
    previous_macd_hist = float(macd_hist.iloc[-2])

    early_long_points = 0
    early_short_points = 0

    # EMA 9 mulai bergerak naik atau turun
    if last_ema9 > previous_ema9:
        early_long_points += 1
    elif last_ema9 < previous_ema9:
        early_short_points += 1

    # MACD Histogram mulai menguat atau melemah
    if last_macd > previous_macd_hist:
        early_long_points += 1
    elif last_macd < previous_macd_hist:
        early_short_points += 1

    # RSI mulai naik atau turun
    if last_rsi > previous_rsi:
        early_long_points += 1
    elif last_rsi < previous_rsi:
        early_short_points += 1

    if (
        early_long_points >= 2
        and early_long_points > early_short_points
    ):
        early_direction = "POTENSI LONG"

    elif (
        early_short_points >= 2
        and early_short_points > early_long_points
    ):
        early_direction = "POTENSI SHORT"

    else:
        early_direction = "NETRAL"

    early_score = max(
        early_long_points,
        early_short_points
    )

    # =================================
    # FILTER ARAH UTAMA - TETAP
    # =================================

    long_points = 0
    short_points = 0

    if last_ema9 > last_ema21:
        long_points += 1
    elif last_ema9 < last_ema21:
        short_points += 1

    if last_rsi > 50:
        long_points += 1
    elif last_rsi < 50:
        short_points += 1

    if last_macd > 0:
        long_points += 1
    elif last_macd < 0:
        short_points += 1

    if long_points == 3:
        direction = "LONG"
    elif short_points == 3:
        direction = "SHORT"
    else:
        direction = "WAIT"

    # Entry, SL dan TP dasar
    entry_price = last_price
    risk_distance = last_atr * 1.5

    if direction == "LONG":
        stop_loss = entry_price - risk_distance
        take_profit_1 = entry_price + (risk_distance * 1.5)
        take_profit_2 = entry_price + (risk_distance * 2)

    elif direction == "SHORT":
        stop_loss = entry_price + risk_distance
        take_profit_1 = entry_price - (risk_distance * 1.5)
        take_profit_2 = entry_price - (risk_distance * 2)

    else:
        entry_price = 0
        stop_loss = 0
        take_profit_1 = 0
        take_profit_2 = 0

    return {
        "price": last_price,
        "rsi": last_rsi,
        "direction": direction,
        "long_points": long_points,
        "short_points": short_points,
        "volume_ratio": volume_ratio,
        "momentum_pct": momentum_pct,
        "atr": last_atr,
        "entry": entry_price,
        "stop_loss": stop_loss,
        "take_profit_1": take_profit_1,
        "take_profit_2": take_profit_2,

        # Data deteksi dini
        "early_direction": early_direction,
        "early_long_points": early_long_points,
        "early_short_points": early_short_points,
        "early_score": early_score
    }


if st.button("SCAN 100 KOIN OKX LIVE", type="primary",
             use_container_width=True):

    results = []
    errors = []

    progress = st.progress(0)
    status = st.empty()

    try:
        OKX_SYMBOLS = okx_get_top_100_symbols()

        if not OKX_SYMBOLS:
            st.error("Tidak ditemukan kontrak OKX USDT-SWAP.")
            st.stop()

        # Ambil harga live seluruh koin dalam satu permintaan
        live_prices = okx_get_live_prices(OKX_SYMBOLS)

        st.success(
            f"Berhasil mengambil {len(OKX_SYMBOLS)} koin OKX."
        )

    except Exception as e:
        st.error(f"Gagal mengambil data OKX: {e}")
        st.stop()

    total_tasks = len(OKX_SYMBOLS) * len(OKX_TIMEFRAMES)
    completed = 0

    for symbol in OKX_SYMBOLS:

        row = {
            "Koin": symbol,
            "Harga": None,
            "15 Menit": "ERROR",
            "30 Menit": "ERROR",
            "1 Jam": "ERROR",
            "4 Jam": "WAIT",
            "1 Hari": "WAIT",
            "Entry": None,
            "Stop Loss": None,
            "TP1": None,
            "TP2": None,
            "Risk/Reward": None,
            "Status Entry": "BELUM ADA SINYAL",
            "Kualitas Entry": "BELUM ADA SINYAL",
            "Kualitas Tren": "BELUM ADA SINYAL",
            "Peringatan Momentum": "BELUM ADA SINYAL",
            "Momentum Awal": "NETRAL",
            "Skor Momentum Awal": "0/3",
            "_long_points": 0,
            "_short_points": 0,
            "_long_volume": 0,
            "_short_volume": 0,
            "_long_momentum": 0,
            "_short_momentum": 0,
        }

        for timeframe in OKX_TIMEFRAMES:

            try:
                candles = okx_get_candles(symbol, timeframe)
                analysis = okx_analyze_candles(candles)

                if analysis["volume_ratio"] >= 1.2:
                    if analysis["momentum_pct"] > 0:
                        row["_long_volume"] += 1
                    elif analysis["momentum_pct"] < 0:
                        row["_short_volume"] += 1

                if analysis["momentum_pct"] > 0:
                    row["_long_momentum"] += 1
                elif analysis["momentum_pct"] < 0:
                    row["_short_momentum"] += 1

                row["_long_points"] += analysis["long_points"]
                row["_short_points"] += analysis["short_points"]

                if timeframe == "15m":
                    row["15 Menit"] = analysis["direction"]
                    row["RSI 15m"] = round(analysis["rsi"], 2)
                    row["_candle_entry"] = analysis["price"]
                    row["_atr_15m"] = analysis["atr"]

                    # Momentum Early Detection
                    row["Momentum Awal"] = analysis["early_direction"]

                    row["Skor Momentum Awal"] = (
                        f'{analysis["early_long_points"]}/3 LONG | '
                        f'{analysis["early_short_points"]}/3 SHORT'
                        )

                elif timeframe == "30m":
                    row["30 Menit"] = analysis["direction"]

                
                elif timeframe == "1H":
                    row["1 Jam"] = analysis["direction"]

                elif timeframe == "4H":
                    row["4 Jam"] = analysis["direction"]

                elif timeframe == "1D":
                    row["1 Hari"] = analysis["direction"]


            except Exception as e:
                errors.append(f"{symbol} {timeframe}: {str(e)}")

            completed += 1
            progress.progress(completed / total_tasks)
            status.write(
                f"Menganalisis {symbol} - {timeframe}"
            )

        
        # Hitung konfirmasi 5 timeframe
        votes = [
            row["15 Menit"],
            row["30 Menit"],
            row["1 Jam"],
            row["4 Jam"],
            row["1 Hari"]
        ]

        long_votes = votes.count("LONG")
        short_votes = votes.count("SHORT")

        
        # Skor berdasarkan 5 timeframe x 3 indikator
        long_score = round(row["_long_points"] / 15 * 100)
        short_score = round(row["_short_points"] / 15 * 100)


        row["Skor LONG"] = long_score
        row["Skor SHORT"] = short_score

        # FILTER KONFIRMASI ASLI - TIDAK DIUBAH
        if (
            long_votes >= 2
            and long_score >= 67
            and long_score - short_score >= 20
            and row["_long_volume"] >= 2
            and row["_long_momentum"] >= 2
        ):
            row["Sinyal"] = "LONG"

        elif (
            short_votes >= 2
            and short_score >= 67
            and short_score - long_score >= 20
            and row["_short_volume"] >= 2
            and row["_short_momentum"] >= 2
        ):
            row["Sinyal"] = "SHORT"

        
        else:
            row["Sinyal"] = "WAIT"

        # SMART TREND FILTER 4H DAN 1D
        trend_4h = row["4 Jam"]
        trend_1d = row["1 Hari"]
        signal = row["Sinyal"]

        if signal == "LONG":
            if trend_4h == "LONG" and trend_1d == "LONG":
                row["Kualitas Tren"] = "TREN KUAT - SELARAS"
            elif trend_4h == "SHORT" and trend_1d == "SHORT":
                row["Kualitas Tren"] = "KONFLIK - LAWAN ARAH"
            elif trend_4h == "SHORT" or trend_1d == "SHORT":
                row["Kualitas Tren"] = "KONFLIK TREN"
            else:
                row["Kualitas Tren"] = "BELUM TERKONFIRMASI"

        elif signal == "SHORT":
            if trend_4h == "SHORT" and trend_1d == "SHORT":
                row["Kualitas Tren"] = "TREN KUAT - SELARAS"
            elif trend_4h == "LONG" and trend_1d == "LONG":
                row["Kualitas Tren"] = "KONFLIK - LAWAN ARAH"
            elif trend_4h == "LONG" or trend_1d == "LONG":
                row["Kualitas Tren"] = "KONFLIK TREN"
            else:
                row["Kualitas Tren"] = "BELUM TERKONFIRMASI"
        else:
            row["Kualitas Tren"] = "BELUM ADA SINYAL"
            
        # PERINGATAN MOMENTUM BERLAWANAN
        momentum_awal = row["Momentum Awal"]
        signal = row["Sinyal"]

        if signal == "LONG":
            if momentum_awal == "POTENSI SHORT":
                row["Peringatan Momentum"] = "WASPADA - MOMENTUM SHORT"
            elif momentum_awal == "POTENSI LONG":
                row["Peringatan Momentum"] = "MOMENTUM SELARAS"
            else:
                row["Peringatan Momentum"] = "MOMENTUM NETRAL"

        elif signal == "SHORT":
            if momentum_awal == "POTENSI LONG":
                row["Peringatan Momentum"] = "WASPADA - MOMENTUM LONG"
            elif momentum_awal == "POTENSI SHORT":
                row["Peringatan Momentum"] = "MOMENTUM SELARAS"
            else:
                row["Peringatan Momentum"] = "MOMENTUM NETRAL"

        else:
            row["Peringatan Momentum"] = "BELUM ADA SINYAL"


        row["Kesesuaian TF"] = (
            f"{max(long_votes, short_votes)}/5"
        )

        row["Kekuatan Sinyal"] = max(
            long_score, short_score
        )


        # HARGA LIVE TERBARU
        live_price = live_prices.get(symbol)
        candle_entry = row.get("_candle_entry", 0)
        atr_value = row.get("_atr_15m", 0)

        if live_price is not None:
            row["Harga"] = live_price

        
        # ENTRY, DYNAMIC SL DAN TP BALANCED
        if row["Sinyal"] in ["LONG", "SHORT"]:

            if (
                live_price is None
                or candle_entry <= 0
                or atr_value <= 0
            ):
                row["Status Entry"] = "DATA HARGA TIDAK TERSEDIA"

            else:
                # Hindari mengejar harga yang sudah bergerak jauh
                price_distance = abs(
                    live_price - candle_entry
                )
                
                # FRESH SIGNAL DETECTION
                if price_distance <= atr_value * 0.25:
                    row["Kualitas Entry"] = "SANGAT SEGAR"

                elif price_distance <= atr_value * 0.50:
                    row["Kualitas Entry"] = "SEGAR"

                elif price_distance <= atr_value * 0.75:
                    row["Kualitas Entry"] = "MENDEKATI BATAS"

                else:
                    row["Kualitas Entry"] = "TERLALU JAUH"


                if price_distance > atr_value * 0.75:

                    row["Status Entry"] = "TUNGGU HARGA"

                else:
                    entry = live_price

                    # DYNAMIC SL BERDASARKAN VOLATILITAS
                    atr_percent = (atr_value / entry) * 100

                    if atr_percent < 0.5:
                        atr_multiplier = 2.0
                    elif atr_percent <= 1.2:
                        atr_multiplier = 1.8
                    else:
                        atr_multiplier = 2.2

                    risk = atr_value * atr_multiplier

                    row["Entry"] = round(entry, 10)

                    if row["Sinyal"] == "LONG":

                        row["Stop Loss"] = round(
                            entry - risk, 10
                        )

                        row["TP1"] = round(
                            entry + (risk * 1.5), 10
                        )

                        row["TP2"] = round(
                            entry + (risk * 2.5), 10
                        )

                    elif row["Sinyal"] == "SHORT":

                        row["Stop Loss"] = round(
                            entry + risk, 10
                        )

                        row["TP1"] = round(
                            entry - (risk * 1.5), 10
                        )

                        row["TP2"] = round(
                            entry - (risk * 2.5), 10
                        )

                    row["Risk/Reward"] = "1:2.5"
                    row["Status Entry"] = "SIAP DIPANTAU"


        

        row["Konfirmasi Volume"] = (
            f'{row["_long_volume"]}/5 LONG | '
            f'{row["_short_volume"]}/5 SHORT'
        )

        row["Konfirmasi Momentum"] = (
            f'{row["_long_momentum"]}/5 LONG | '
            f'{row["_short_momentum"]}/5 SHORT'
        )

        # Hapus kolom internal
        row.pop("_long_points", None)
        row.pop("_short_points", None)
        row.pop("_long_volume", None)
        row.pop("_short_volume", None)
        row.pop("_long_momentum", None)
        row.pop("_short_momentum", None)
        row.pop("_candle_entry", None)
        row.pop("_atr_15m", None)

        results.append(row)


    progress.empty()
    status.empty()

    df_scanner = pd.DataFrame(results)

    df_scanner = df_scanner.sort_values(
        "Kekuatan Sinyal",
        ascending=False
    )

    st.success("Pemindaian OKX LIVE selesai")

    # Tampilkan seluruh hasil scan
    st.subheader("HASIL SCAN 100 KOIN")

    st.dataframe(
        df_scanner,
        use_container_width=True,
        hide_index=True
    )

    # Maksimal 10 sinyal yang lolos filter
    confirmed = df_scanner[
        (df_scanner["Sinyal"].isin(["LONG", "SHORT"])) &
        (df_scanner["Status Entry"] == "SIAP DIPANTAU")
    ].nlargest(10, "Kekuatan Sinyal")

    st.subheader("10 SINYAL TERKONFIRMASI")

    if not confirmed.empty:
        st.dataframe(
            confirmed,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info(
            "Belum ada sinyal yang memenuhi seluruh filter "
            "dan kondisi harga entry. Tidak ada sinyal yang dipaksakan."
        )

    if errors:
        with st.expander(
            f"Detail data yang gagal diambil ({len(errors)})"
        ):
            for error in errors:
                st.write(error)

    st.warning(
        "Harga Entry menggunakan ticker live saat awal pemindaian. "
        "Harga dapat berubah sebelum transaksi dilakukan. "
        "Periksa kembali harga dan risiko secara manual. "
        "Sinyal bukan jaminan profit."
    )
                 


# ===== TES DATA HISTORIS OKX 5 TIMEFRAME =====

st.divider()
st.subheader("TES DATA HISTORIS OKX - 5 TIMEFRAME")

if st.button("TES HISTORI BTC 5 TIMEFRAME", type="primary"):

    timeframes_test = ["15m", "30m", "1H", "4H", "1D"]

    target_candles = {
        "15m": 3000,
        "30m": 3000,
        "1H": 1200,
        "4H": 1200,
        "1D": 1200
    }

    hasil_test = []

    for timeframe in timeframes_test:

        try:
            with st.spinner(
                f"Mengambil data BTC timeframe {timeframe}..."
            ):

                df_test = okx_get_historical_candles(
    "BTC-USDT-SWAP",
    timeframe,
    total_candles=target_candles[timeframe]
)

            hasil_test.append({
                "Timeframe": timeframe,
                "Jumlah Candle": len(df_test),
                "Status": "BERHASIL",
                "Candle Terlama": pd.to_datetime(
                    df_test["timestamp"].iloc[0],
                    unit="ms",
                    utc=True
                ),
                "Candle Terbaru": pd.to_datetime(
                    df_test["timestamp"].iloc[-1],
                    unit="ms",
                    utc=True
                )
            })

        except Exception as e:

            hasil_test.append({
                "Timeframe": timeframe,
                "Jumlah Candle": 0,
                "Status": "GAGAL",
                "Candle Terlama": "-",
                "Candle Terbaru": str(e)
            })

    st.subheader("HASIL PENGUJIAN")

    st.dataframe(
        pd.DataFrame(hasil_test),
        use_container_width=True
    )

    berhasil = sum(
        1 for item in hasil_test
        if item["Status"] == "BERHASIL"
    )

    st.write(
        f"Berhasil: {berhasil} dari {len(timeframes_test)} timeframe."
    )
    
# ===== TES PENGGABUNGAN DATA BACKTEST =====

st.divider()
st.subheader("TES PENGGABUNGAN DATA BACKTEST")

if st.button("UJI PENGGABUNGAN 5 TIMEFRAME BTC"):

    jumlah = {
        "15m": 3000,
        "30m": 3000,
        "1H": 1200,
        "4H": 1200,
        "1D": 1200
    }

    try:
        timeframes = ["15m", "30m", "1H", "4H", "1D"]
        dataframes = {}

        progress = st.progress(0)

        for i, timeframe in enumerate(timeframes):

            df = okx_get_historical_candles(
                "BTC-USDT-SWAP",
                timeframe,
                total_candles=jumlah[timeframe]
            )

            dataframes[timeframe] = okx_prepare_backtest_features(
                df,
                timeframe
            )

            progress.progress((i + 1) / len(timeframes))

        merged = okx_merge_backtest_timeframes(dataframes)

        progress.empty()

        st.success("PENGGABUNGAN 5 TIMEFRAME BERHASIL")

        st.write("Jumlah baris hasil:", len(merged))

        kolom_tampil = [
            "close_time",
            "direction_15m",
            "direction_30m",
            "direction_1H",
            "direction_4H",
            "direction_1D",
            "atr_15m"
        ]

        st.dataframe(
            merged[kolom_tampil].tail(20),
            use_container_width=True
        )

    except Exception as e:
        st.error("Penggabungan timeframe gagal")
        st.exception(e)

    # ===== ANALISIS PERFORMA KATEGORI TIMEFRAME =====

def okx_analyze_timeframe_category(trades):

    if trades.empty:
        return pd.DataFrame()

    df = trades[
        trades["Status"].isin(["TP", "SL"])
    ].copy()

    hasil = []

    for kategori in ["KUAT", "SEDANG", "MINIMAL"]:

        data = df[
            df["Kategori TF"] == kategori
        ].copy()

        profit = pd.to_numeric(
            data["Profit Bersih (%)"],
            errors="coerce"
        ).dropna()

        menang = profit[profit > 0]
        kalah = profit[profit < 0]

        total_profit = menang.sum()
        total_loss = abs(kalah.sum())

        if total_loss > 0:
            profit_factor = total_profit / total_loss
        elif total_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0

        hasil.append({
            "Kategori TF": kategori,
            "Total Transaksi": len(profit),
            "Menang": len(menang),
            "Kalah": len(kalah),
            "Win Rate (%)": (
                len(menang) / len(profit) * 100
                if len(profit) > 0 else 0
            ),
            "Profit Factor": profit_factor,
            "Rata-rata Profit (%)": (
                menang.mean() if len(menang) > 0 else 0
            ),
            "Rata-rata Loss (%)": (
                kalah.mean() if len(kalah) > 0 else 0
            )
        })

    return pd.DataFrame(hasil)
    
# ===== ANALISIS JUMLAH TIMEFRAME SEARAH =====

def okx_analyze_timeframe_alignment(trades):

    if trades.empty:
        return pd.DataFrame()

    df = trades[
        trades["Status"].isin(["TP", "SL"])
    ].copy()

    hasil = []

    for jumlah_tf in [2, 3, 4, 5]:

        data = df[
            df["TF Searah"] == jumlah_tf
        ].copy()

        profit = pd.to_numeric(
            data["Profit Bersih (%)"],
            errors="coerce"
        ).dropna()

        menang = profit[profit > 0]
        kalah = profit[profit < 0]

        total_profit = menang.sum()
        total_loss = abs(kalah.sum())

        if total_loss > 0:
            profit_factor = total_profit / total_loss
        elif total_profit > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0

        hasil.append({
            "Timeframe Searah": f"{jumlah_tf}/5",
            "Total Transaksi": len(profit),
            "Menang": len(menang),
            "Kalah": len(kalah),
            "Win Rate (%)": (
                len(menang) / len(profit) * 100
                if len(profit) > 0 else 0
            ),
            "Profit Factor": profit_factor,
            "Rata-rata Profit (%)": (
                menang.mean() if len(menang) > 0 else 0
            ),
            "Rata-rata Loss (%)": (
                kalah.mean() if len(kalah) > 0 else 0
            )
        })

    return pd.DataFrame(hasil)
    
# ===== PEMBAGIAN DATA BACKTEST KRONOLOGIS =====

def okx_split_backtest_periods(signals, train_ratio=0.70):

    if signals.empty:
        raise ValueError("Data backtest kosong.")

    if len(signals) < 20:
        raise ValueError("Data terlalu sedikit untuk pengujian.")

    split_index = int(len(signals) * train_ratio)

    periode_awal = signals.iloc[:split_index].copy()
    periode_akhir = signals.iloc[split_index:].copy()

    return periode_awal, periode_akhir


    

# ===== MENJALANKAN BACKTEST TP1 DAN TP2 =====

st.divider()
st.subheader("HASIL BACKTEST OKX")

if st.button("JALANKAN BACKTEST TP1 DAN TP2", type="primary"):

    try:
        timeframes = ["15m", "30m", "1H", "4H", "1D"]

        jumlah = {
            "15m": 3000,
            "30m": 3000,
            "1H": 1200,
            "4H": 1200,
            "1D": 1200
        }

        dataframes = {}

        progress = st.progress(0)
        status = st.empty()

        # AMBIL DATA HISTORIS 5 TIMEFRAME
        for i, timeframe in enumerate(timeframes):

            status.write(f"Mengambil data {timeframe}...")

            df = okx_get_historical_candles(
                "BTC-USDT-SWAP",
                timeframe,
                total_candles=jumlah[timeframe]
            )

            dataframes[timeframe] = okx_prepare_backtest_features(
                df,
                timeframe
            )

            progress.progress((i + 1) / len(timeframes))

        # GABUNGKAN 5 TIMEFRAME
        status.write("Menggabungkan data timeframe...")

        merged = okx_merge_backtest_timeframes(dataframes)

        # BENTUK SINYAL HISTORIS
        signals = okx_generate_backtest_signals(merged)

        # SIMULASI TP1
        hasil_tp1 = okx_simulate_backtest(
            signals,
            target_r=1.5
        )

        # SIMULASI TP2
        hasil_tp2 = okx_simulate_backtest(
            signals,
            target_r=2.5
        )
        # ===== ANALISIS EQUITY CURVE DAN MDD =====

        hasil_tp1, metrik_tp1 = okx_analyze_equity(
            hasil_tp1,
            initial_balance=100
        )
                # ANALISIS PERFORMA TP1 DAN TP2
        performa_tp1 = okx_analyze_performance(hasil_tp1)
        performa_tp2 = okx_analyze_performance(hasil_tp2)
        
        # ANALISIS JUMLAH TIMEFRAME SEARAH
        alignment_tp1 = okx_analyze_timeframe_alignment(
            hasil_tp1
        )
        
        alignment_tp2 = okx_analyze_timeframe_alignment(
            hasil_tp2
        )
        
        # ===== UJI KONSISTENSI DUA PERIODE =====

        # Pastikan data berurutan berdasarkan waktu
        signals = signals.sort_values(
            "close_time"
        ).reset_index(drop=True)

        periode_awal, periode_akhir = (
            okx_split_backtest_periods(
                signals,
                train_ratio=0.70
            )
        )

        # SIMULASI PERIODE AWAL
        awal_tp1 = okx_simulate_backtest(
            periode_awal,
            target_r=1.5
        )

        awal_tp2 = okx_simulate_backtest(
            periode_awal,
            target_r=2.5
        )

        # SIMULASI PERIODE AKHIR
        akhir_tp1 = okx_simulate_backtest(
            periode_akhir,
            target_r=1.5
        )

        akhir_tp2 = okx_simulate_backtest(
            periode_akhir,
            target_r=2.5
        )

        # ANALISIS PERFORMA
        performa_awal_tp1 = okx_analyze_performance(
            awal_tp1
        )

        performa_awal_tp2 = okx_analyze_performance(
            awal_tp2
        )

        performa_akhir_tp1 = okx_analyze_performance(
            akhir_tp1
        )

        performa_akhir_tp2 = okx_analyze_performance(
            akhir_tp2
        )
        
        # ===== ANALISIS TIMEFRAME PER PERIODE =====

        tf_awal_tp1 = okx_analyze_timeframe_alignment(
            awal_tp1
        )

        tf_awal_tp2 = okx_analyze_timeframe_alignment(
            awal_tp2
        )

        tf_akhir_tp1 = okx_analyze_timeframe_alignment(
            akhir_tp1
        )

        tf_akhir_tp2 = okx_analyze_timeframe_alignment(
            akhir_tp2
        )

        st.subheader("KONSISTENSI TIMEFRAME PER PERIODE")

        st.markdown("### Periode Awal - TP1")
        st.dataframe(tf_awal_tp1, use_container_width=True)

        st.markdown("### Periode Awal - TP2")
        st.dataframe(tf_awal_tp2, use_container_width=True)

        st.markdown("### Periode Akhir - TP1")
        st.dataframe(tf_akhir_tp1, use_container_width=True)

        st.markdown("### Periode Akhir - TP2")
        st.dataframe(tf_akhir_tp2, use_container_width=True)


        # TAMPILKAN HASIL
        st.subheader("UJI KONSISTENSI STRATEGI")

        st.markdown("### Periode Awal - 70% Data")

        st.write("TP1")
        st.json(performa_awal_tp1)

        st.write("TP2")
        st.json(performa_awal_tp2)

        st.markdown("### Periode Akhir - 30% Data")

        st.write("TP1")
        st.json(performa_akhir_tp1)

        st.write("TP2")
        st.json(performa_akhir_tp2)

        
        st.subheader("ANALISIS JUMLAH TIMEFRAME SEARAH")
        
        st.markdown("### TP1 - Target 1,5R")
        st.dataframe(
            alignment_tp1,
            use_container_width=True,
            hide_index=True
        )
        
        st.markdown("### TP2 - Target 2,5R")
        st.dataframe(
            alignment_tp2,
            use_container_width=True,
            hide_index=True
        )

                # ANALISIS KATEGORI TIMEFRAME
        analisis_tf_tp1 = okx_analyze_timeframe_category(
            hasil_tp1
        )

        analisis_tf_tp2 = okx_analyze_timeframe_category(
            hasil_tp2
        )

        st.subheader("ANALISIS KUALITAS TIMEFRAME")

        st.markdown("### TP1 - Target 1,5R")
        st.dataframe(
            analisis_tf_tp1,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("### TP2 - Target 2,5R")
        st.dataframe(
            analisis_tf_tp2,
            use_container_width=True,
            hide_index=True
        )

        st.subheader("ANALISIS PERFORMA STRATEGI")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### TP1")
            st.json(performa_tp1)

        with col2:
            st.markdown("### TP2")
            st.json(performa_tp2)

        hasil_tp2, metrik_tp2 = okx_analyze_equity(
            hasil_tp2,
            initial_balance=100
        )
        # ANALISIS PERFORMA TP1 DAN TP2
        performa_tp1 = okx_analyze_performance(hasil_tp1)
        performa_tp2 = okx_analyze_performance(hasil_tp2)

        progress.empty()
        status.empty()

        st.success("BACKTEST SELESAI")

        st.write("Jumlah data historis:", len(merged))
                # RINGKASAN PERFORMA TP1 DAN TP2
        st.subheader("RINGKASAN PERFORMA")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### TP1 (1,5R)")
            st.metric(
                "Win Rate",
                f"{performa_tp1['Win Rate (%)']:.2f}%"
            )
            st.metric(
                "Profit Factor",
                f"{performa_tp1['Profit Factor']:.2f}"
            )
            st.metric(
                "Transaksi Menang",
                performa_tp1["Transaksi Menang"]
            )
            st.metric(
                "Transaksi Kalah",
                performa_tp1["Transaksi Kalah"]
            )

        with col2:
            st.markdown("### TP2 (2,5R)")
            st.metric(
                "Win Rate",
                f"{performa_tp2['Win Rate (%)']:.2f}%"
            )
            st.metric(
                "Profit Factor",
                f"{performa_tp2['Profit Factor']:.2f}"
            )
            st.metric(
                "Transaksi Menang",
                performa_tp2["Transaksi Menang"]
            )
            st.metric(
                "Transaksi Kalah",
                performa_tp2["Transaksi Kalah"]
            )

        st.subheader("Distribusi Sinyal")
        st.write(signals["Sinyal"].value_counts())

        st.subheader("Hasil TP1 (1,5R)")
        st.write("Jumlah transaksi:", len(hasil_tp1))
        st.dataframe(hasil_tp1, use_container_width=True)

        st.subheader("Hasil TP2 (2,5R)")
        st.write("Jumlah transaksi:", len(hasil_tp2))
        st.dataframe(hasil_tp2, use_container_width=True)

    except Exception as e:
        st.error("Backtest gagal dijalankan")
        st.exception(e)
