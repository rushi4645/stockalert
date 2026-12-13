import os
import json
import time
import pickle
import threading
from datetime import datetime, time as dtime
import pytz
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, request, send_file

os.makedirs("/tmp/yf_tz_cache", exist_ok=True)
yf.set_tz_cache_location("/tmp/yf_tz_cache")

IST = pytz.timezone("Asia/Kolkata")
PORT = int(os.environ.get("PORT", 8820))
MIN_PRICE = 100.0
CACHE_FILE = "/tmp/replay_5m_cache.pkl"
WATCHLIST_FILE = "/tmp/watchlist.json"
WORKER_LOCK_FILE = "/tmp/ob_scanner_worker.lock"

app = Flask(__name__)

scanner_state = {
    "status": "READY (OFF-HOURS)",
    "last_scan_ist": "--:--:--",
    "scanned_count": 0,
    "active_obs": []
}
state_lock = threading.Lock()
replay_lock = threading.Lock()
bg_started = False

replay_cache = {
    "loaded": False,
    "loading": False,
    "progress": "Starting...",
    "error": None,
    "available_dates": [],
    "data_by_sym": {},
    "live_data_by_sym": {},
    "step_memo": {}
}

FALLBACK_FNO = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "BHARTIARTL",
    "AXISBANK", "LT", "BAJFINANCE", "KOTAKBANK", "M&M", "TATAMOTORS", "SUNPHARMA",
    "TITAN", "TRENT", "BEL", "HAL", "BHARATFORG", "COFORGE", "SRF", "DLF",
    "GODREJPROP", "CHOLAFIN", "INDUSINDBK", "ADANIPORTS", "ADANIENT", "DIXON",
    "PERSISTENT", "LTIM", "TECHM", "HCLTECH", "WIPRO", "JSWSTEEL", "TATASTEEL",
    "HINDALCO", "VEDL", "BPCL", "ONGC", "NTPC", "POWERGRID", "COALINDIA",
    "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "TVSMOTOR", "HEROMOTOCO", "APOLLOHOSP",
    "SWIGGY"
]


def load_watchlist() -> list[str]:
    if os.path.exists(WATCHLIST_FILE):
        try:
            with open(WATCHLIST_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return sorted({str(s).strip().upper() for s in data if str(s).strip()})
        except Exception:
            pass
    return []


def save_watchlist(symbols: list[str]) -> list[str]:
    cleaned = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    try:
        with open(WATCHLIST_FILE, "w", encoding="utf-8") as f:
            json.dump(cleaned, f, indent=2)
    except Exception:
        pass
    return cleaned


def load_nse_fno_symbols():
    csv_path = "nse_fno_stocks.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        col = "yf_ticker" if "yf_ticker" in df.columns else df.columns[0]
        tickers = [
            s if str(s).endswith(".NS") else f"{str(s).strip()}.NS"
            for s in df[col].dropna().unique()
        ]
        tickers = [
            t for t in tickers
            if not t.startswith(("NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"))
        ]
        if tickers:
            return tickers
    return [f"{s}.NS" for s in FALLBACK_FNO]


def _day(idx):
    return pd.Index(idx.tz_convert(IST).date)


def _hm(t):
    return pd.Timestamp(t).tz_convert(IST).strftime("%H:%M")


def trim_incomplete_live_bar(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return df
    current_bar_start = pd.Timestamp(datetime.now(IST)).floor("5min")
    if df.index[-1].floor("5min") == current_bar_start:
        return df.iloc[:-1]
    return df


def compute_structure_events(df: pd.DataFrame, swing_n: int = 2) -> list[dict]:
    h_all, l_all = df["high"].values, df["low"].values
    pivots = []
    for i in range(swing_n, len(df) - swing_n):
        if h_all[i] == h_all[i - swing_n : i + swing_n + 1].max():
            pivots.append((df.index[i], "H", float(h_all[i]), df.index[i + swing_n]))
        if l_all[i] == l_all[i - swing_n : i + swing_n + 1].min():
            pivots.append((df.index[i], "L", float(l_all[i]), df.index[i + swing_n]))
    if not pivots:
        return []

    sw = pd.DataFrame(pivots, columns=["time", "kind", "price", "confirmed_at"]).sort_values("confirmed_at")

    events, trend = [], 0
    hi = lo = used_hi = used_lo = None
    j = 0
    times, closes = df.index, df["close"].values
    for i, t in enumerate(times):
        while j < len(sw) and sw["confirmed_at"].iloc[j] <= t:
            r = sw.iloc[j]
            if r["kind"] == "H":
                hi = r
            else:
                lo = r
            j += 1
        c = closes[i]
        if hi is not None and c > hi["price"] and used_hi is not hi["time"]:
            events.append({"time": t, "type": "CHoCH" if trend < 0 else "BOS", "dir": "bull", "level": float(hi["price"])})
            trend, used_hi = 1, hi["time"]
        elif lo is not None and c < lo["price"] and used_lo is not lo["time"]:
            events.append({"time": t, "type": "CHoCH" if trend > 0 else "BOS", "dir": "bear", "level": float(lo["price"])})
            trend, used_lo = -1, lo["time"]
    return events


def compute_fvgs(df: pd.DataFrame, lookback: int = 200) -> list[dict]:
    d = df.iloc[-lookback:]
    h, l = d["high"].values, d["low"].values
    out = []
    for i in range(2, len(d)):
        if l[i] > h[i - 2]:
            out.append({"dir": 1, "lo": float(h[i - 2]), "hi": float(l[i]), "i": i})
        elif h[i] < l[i - 2]:
            out.append({"dir": -1, "lo": float(h[i]), "hi": float(l[i - 2]), "i": i})
    for g in out:
        after = slice(g["i"] + 1, len(d))
        lo_after, hi_after = l[after], h[after]
        if g["dir"] > 0:
            g["touched"] = bool((lo_after <= g["hi"]).any())
            g["filled"] = bool((lo_after <= g["lo"]).any())
        else:
            g["touched"] = bool((hi_after >= g["lo"]).any())
            g["filled"] = bool((hi_after >= g["hi"]).any())
        g["time"] = d.index[g["i"]]
        g["status"] = "filled" if g["filled"] else "touched, not filled" if g["touched"] else "untouched"
    return out


def compute_order_blocks(df: pd.DataFrame, events: list[dict], lookback: int = 200) -> list[dict]:
    d = df.iloc[-lookback:]
    o, h, l, c = (d[k].values for k in ("open", "high", "low", "close"))
    idx = {t: i for i, t in enumerate(d.index)}
    out = []
    for e in events:
        k = idx.get(e["time"])
        if k is None:
            continue
        s = 1 if e["dir"] == "bull" else -1
        j = None
        for m in range(k - 1, max(k - 15, 0), -1):
            if (c[m] < o[m]) if s > 0 else (c[m] > o[m]):
                j = m
                break
        if j is None:
            continue
        ob = {
            "dir": s,
            "lo": float(l[j]),
            "hi": float(h[j]),
            "time": d.index[j],
            "formed": d.index[k],
            "type": e["type"]
        }
        after = slice(k + 1, len(d))
        ob["tested"] = bool(((l[after] <= ob["hi"]) if s > 0 else (h[after] >= ob["lo"])).any())
        ob["broken"] = bool(((c[after] < ob["lo"]) if s > 0 else (c[after] > ob["hi"])).any())
        out.append(ob)
    return out


def compute_vwap(df: pd.DataFrame):
    if "volume" not in df or df["volume"].fillna(0).sum() == 0:
        return None
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = _day(df.index)
    v = df["volume"].fillna(0)
    return (tp * v).groupby(day.values).cumsum() / v.groupby(day.values).cumsum().replace(0, np.nan)


def compute_smc_read(df_lower: pd.DataFrame) -> dict | None:
    if len(df_lower) < 15:
        return None
    events = compute_structure_events(df_lower, swing_n=2)
    if not events:
        return None

    day = _day(df_lower.index)
    unique_days = sorted(set(day))
    active_day = day[-1]
    today = df_lower[np.asarray(day == active_day)]
    prev = df_lower[np.asarray(day == unique_days[-2])] if len(unique_days) > 1 else None
    last = float(df_lower["close"].iloc[-1])

    all_obs = [x for x in compute_order_blocks(df_lower, events, lookback=200) if not x["broken"]]
    obs = [x for x in all_obs if x["time"].tz_convert(IST).date() == active_day]
    if not obs:
        return None

    all_fv = [x for x in compute_fvgs(df_lower, lookback=200) if not x["filled"]]
    fv = [x for x in all_fv if x["time"].tz_convert(IST).date() == active_day]

    def near(zs):
        return sorted(zs, key=lambda z: abs((z["lo"] + z["hi"]) / 2 - last))[:3]

    def fmt(z):
        edge = z["hi"] if last > z["hi"] else (z["lo"] if last < z["lo"] else last)
        return {
            "dir": z["dir"],
            "lo": round(z["lo"], 2),
            "hi": round(z["hi"], 2),
            "iso": z["time"].isoformat(),
            "hm": _hm(z["time"]),
            "formedHm": _hm(z["formed"]) if "formed" in z else _hm(z["time"]),
            "eventType": z.get("type", "FVG"),
            "dist_pct": round(((edge / last) - 1) * 100, 2),
            **({"tested": z["tested"]} if "tested" in z else {"status": z["status"]})
        }

    liq = {}
    if prev is not None and len(prev):
        liq["pdh"] = round(float(prev["high"].max()), 2)
        liq["pdl"] = round(float(prev["low"].min()), 2)
        liq["pdc"] = round(float(prev["close"].iloc[-1]), 2)

    m = (today.index.tz_convert(IST).hour * 60 + today.index.tz_convert(IST).minute) - 555
    orng = today[np.asarray(m < 15)]
    if len(orng):
        liq["or_hi"] = round(float(orng["high"].max()), 2)
        liq["or_lo"] = round(float(orng["low"].min()), 2)

    swept = []
    for k, side in (("pdh", 1), ("pdl", -1)):
        if k in liq:
            hit = today[today["high"] > liq[k]] if side > 0 else today[today["low"] < liq[k]]
            if len(hit):
                swept.append(f"{k.upper()} {_hm(hit.index[0])}")
    liq["swept"] = swept

    vw = compute_vwap(df_lower)
    vwap_val = round(float(vw.iloc[-1]), 2) if vw is not None and not np.isnan(vw.iloc[-1]) else None
    up = today[today["close"] >= today["open"]]["volume"].sum()
    tot = today["volume"].sum()
    buyers_pct = round(float(up / tot * 100)) if tot else None

    return {
        "session_date": active_day.strftime("%Y-%m-%d"),
        "raw_obs": obs,
        "nearest_obs": [fmt(z) for z in near(obs)],
        "chart_obs": [fmt(z) for z in obs[-8:]],
        "nearest_fvgs": [fmt(z) for z in near(fv)],
        "chart_fvgs": [fmt(z) for z in fv[-8:]],
        "liquidity": liq,
        "vwap": vwap_val,
        "buyers_pct": buyers_pct
    }


def detect_5m_order_blocks_at_slice(clean_sym, closed):
    if closed is None or len(closed) < 15:
        return []

    ltp = float(closed["Close"].iloc[-1])
    if ltp < MIN_PRICE:
        return []

    df_lower = closed.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })

    smc_data = compute_smc_read(df_lower)
    if not smc_data or not smc_data["raw_obs"]:
        return []

    raw_obs = smc_data["raw_obs"]
    avg_vol = float(closed["Volume"].iloc[-30:].mean()) if "Volume" in closed.columns else 0.0
    cutoff_iso = closed.index[-1].isoformat()
    session_date = smc_data["session_date"]
    formatted_zones = []

    for ob in raw_obs:
        is_bull = ob["dir"] > 0
        zone_low = round(ob["lo"], 2)
        zone_high = round(ob["hi"], 2)
        ob_ts = ob["time"]
        formed_ts = ob["formed"]

        vol_ratio = 1.0
        if avg_vol > 0 and formed_ts in closed.index:
            vol_ratio = round(float(closed.loc[formed_ts, "Volume"] / avg_vol), 2)

        edge = zone_high if ltp > zone_high else (zone_low if ltp < zone_low else ltp)
        dist_pct = round(abs((edge / ltp - 1) * 100), 2)
        is_retesting = (zone_low <= ltp <= zone_high) or (dist_pct <= 0.15)

        formatted_zones.append({
            "id": f"{clean_sym}_{'BULL' if is_bull else 'BEAR'}_{ob_ts.strftime('%Y%m%d_%H%M')}",
            "symbol": clean_sym,
            "sessionDate": session_date,
            "type": "BULLISH" if is_bull else "BEARISH",
            "eventType": ob["type"],
            "ltp": round(ltp, 2),
            "zoneLow": zone_low,
            "zoneHigh": zone_high,
            "fvgTop": smc_data["nearest_fvgs"][0]["hi"] if smc_data["nearest_fvgs"] else zone_high,
            "tested": ob["tested"],
            "volSurge": vol_ratio,
            "createdTime": ob_ts.strftime("%H:%M"),
            "formedTime": formed_ts.strftime("%H:%M"),
            "obTimestamp": ob_ts.isoformat(),
            "cutoffTimestamp": cutoff_iso,
            "status": "RETESTING" if is_retesting else "ACTIVE",
            "distancePct": dist_pct
        })

    chart_zones = formatted_zones[-8:]
    nearest_sorted = sorted(
        formatted_zones,
        key=lambda z: abs((z["zoneLow"] + z["zoneHigh"]) / 2 - ltp)
    )

    primary = dict(nearest_sorted[0])
    primary["allZones"] = chart_zones
    primary["nearestZones"] = nearest_sorted[:4]
    primary["zoneCount"] = len(chart_zones)
    primary["fvgs"] = smc_data["chart_fvgs"]
    primary["nearestFvgs"] = smc_data["nearest_fvgs"]
    primary["liquidity"] = smc_data["liquidity"]
    primary["vwap"] = smc_data["vwap"]
    primary["buyersPct"] = smc_data["buyers_pct"]
    return [primary]


def sync_replay_cache_from_disk(force_refresh: bool = False) -> bool:
    if replay_cache["loaded"] and not force_refresh:
        return True
    if force_refresh or not os.path.exists(CACHE_FILE):
        return False

    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    try:
        with open(CACHE_FILE, "rb") as f:
            saved = pickle.load(f)
        if saved.get("saved_date") == today_str and saved.get("data_by_sym"):
            replay_cache["loaded"] = True
            replay_cache["loading"] = False
            replay_cache["error"] = None
            replay_cache["available_dates"] = saved["available_dates"]
            replay_cache["data_by_sym"] = saved["data_by_sym"]
            replay_cache["step_memo"].clear()
            print(f"[CACHE] Hydrated worker with {len(saved['data_by_sym'])} F&O stocks", flush=True)
            return True
    except Exception as e:
        print(f"[WARN] Cache read failed ({e})", flush=True)
    return False


def download_in_safe_batches(symbols: list[str], period: str = "5d", batch_size: int = 55) -> dict:
    data_map = {}
    total = len(symbols)
    total_batches = (total + batch_size - 1) // batch_size

    for b_idx, i in enumerate(range(0, total, batch_size), start=1):
        batch = symbols[i:i + batch_size]
        replay_cache["progress"] = f"Downloading batch {b_idx}/{total_batches} ({min(i + batch_size, total)}/{total} stocks)..."
        print(f"[BATCH {b_idx}/{total_batches}] {replay_cache['progress']}", flush=True)

        try:
            raw = yf.download(
                tickers=batch,
                period=period,
                interval="5m",
                group_by="ticker",
                threads=2,
                progress=False
            )
        except Exception as e:
            print(f"[WARN] Batch {b_idx} failed: {e}", flush=True)
            continue

        if raw is None or raw.empty:
            continue

        top_cols = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
        for sym in batch:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym not in top_cols:
                    continue
                df = raw[sym].dropna().copy()
            else:
                df = raw.dropna().copy()

            if df.empty or float(df["Close"].iloc[-1]) < MIN_PRICE:
                continue
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC").tz_convert(IST)
            else:
                df.index = df.index.tz_convert(IST)
            # Keep last 220 bars (~3 sessions) to slash memory & replay CPU time
            data_map[sym.replace(".NS", "")] = df.iloc[-220:]

        time.sleep(0.15)
    return data_map


def prepare_replay_session(force_refresh: bool = False):
    with replay_lock:
        if sync_replay_cache_from_disk(force_refresh=force_refresh):
            return True
        if replay_cache["loading"]:
            return False
        replay_cache["loading"] = True
        replay_cache["error"] = None
        replay_cache["progress"] = "Initializing NSE F&O universe..."

    try:
        today_str = datetime.now(IST).strftime("%Y-%m-%d")
        symbols = load_nse_fno_symbols()
        print(f"[DOWNLOAD] Fetching 5d 5m candles for {len(symbols)} NSE F&O stocks...", flush=True)
        data_map = download_in_safe_batches(symbols, period="5d", batch_size=55)

        if not data_map:
            replay_cache["error"] = "Yahoo Finance rate-limited Render IP (0 stocks returned). Click Load Session to retry."
            return False

        all_dates = set()
        for df in data_map.values():
            all_dates.update(ts.date().strftime("%Y-%m-%d") for ts in df.index)

        sorted_dates = sorted(all_dates, reverse=True)
        if not sorted_dates:
            replay_cache["error"] = "No valid trading dates parsed."
            return False

        tmp_file = f"{CACHE_FILE}.tmp.{os.getpid()}"
        try:
            with open(tmp_file, "wb") as f:
                pickle.dump({
                    "saved_date": today_str,
                    "available_dates": sorted_dates,
                    "data_by_sym": data_map
                }, f)
            os.replace(tmp_file, CACHE_FILE)
        except Exception as e:
            print(f"[WARN] Could not save cache: {e}", flush=True)

        replay_cache["loaded"] = True
        replay_cache["available_dates"] = sorted_dates
        replay_cache["data_by_sym"] = data_map
        replay_cache["step_memo"].clear()
        print(f"[READY] Loaded {len(data_map)} F&O stocks across dates: {sorted_dates}", flush=True)
        return True
    except Exception as e:
        replay_cache["error"] = str(e)
        print(f"[ERROR] prepare_replay_session failed: {e}", flush=True)
        return False
    finally:
        replay_cache["loading"] = False


def is_market_window(now_ist):
    if now_ist.weekday() >= 5:
        return False
    return dtime(9, 15) <= now_ist.time() <= dtime(15, 15)


def live_scanner_loop():
    symbols = load_nse_fno_symbols()
    while True:
        now_ist = datetime.now(IST)
        if not is_market_window(now_ist):
            with state_lock:
                scanner_state["status"] = "OFF-HOURS (USE REPLAY)"
                scanner_state["last_scan_ist"] = now_ist.strftime("%H:%M:%S")
                scanner_state["scanned_count"] = len(symbols)
            time.sleep(30)
            continue

        all_obs = []
        live_map = {}
        raw_map = download_in_safe_batches(symbols, period="5d", batch_size=55)
        for clean_sym, df in raw_map.items():
            trimmed = trim_incomplete_live_bar(df)
            if trimmed.empty:
                continue
            live_map[clean_sym] = trimmed
            all_obs.extend(detect_5m_order_blocks_at_slice(clean_sym, trimmed))

        all_obs.sort(key=lambda x: (x["status"] != "RETESTING", x["distancePct"]))
        with state_lock:
            replay_cache["live_data_by_sym"] = live_map
            scanner_state["status"] = "LIVE_09:15_15:15"
            scanner_state["last_scan_ist"] = datetime.now(IST).strftime("%H:%M:%S")
            scanner_state["scanned_count"] = len(raw_map)
            scanner_state["active_obs"] = all_obs

        time.sleep(300 - (int(time.time()) % 300) + 4)


def start_background_workers_once():
    """Ensure only ONE process (not both Gunicorn master and worker) downloads on boot."""
    global bg_started
    if bg_started:
        return
    try:
        # Avoid spawning duplicate downloads in Gunicorn master process
        if "gunicorn" in os.environ.get("SERVER_SOFTWARE", "").lower() and os.getppid() == 1:
            return
    except Exception:
        pass
    bg_started = True
    threading.Thread(target=live_scanner_loop, daemon=True).start()
    threading.Thread(target=prepare_replay_session, daemon=True).start()


start_background_workers_once()


@app.route("/api/health")
def api_health():
    """Instant <5ms health/keep-alive endpoint for cron-job.org."""
    return jsonify({"ok": True, "replay_ready": replay_cache["loaded"]}), 200


@app.route("/")
def index():
    return send_file("ob_scanner_dashboard.html")


@app.route("/api/watchlist", methods=["GET", "POST", "DELETE"])
def api_watchlist():
    wl = load_watchlist()
    if request.method == "POST":
        body = request.get_json(silent=True) or {}
        sym = str(body.get("symbol", "")).strip().upper().replace(".NS", "")
        if sym and sym not in wl:
            wl.append(sym)
            wl = save_watchlist(wl)
    elif request.method == "DELETE":
        sym = request.args.get("symbol", "").strip().upper().replace(".NS", "")
        wl = save_watchlist([s for s in wl if s != sym])
    return jsonify({"watchlist": wl})


@app.route("/api/order-blocks")
def api_order_blocks():
    sync_replay_cache_from_disk(force_refresh=False)
    with state_lock:
        payload = dict(scanner_state)
        payload["replay_ready"] = replay_cache["loaded"]
        return jsonify(payload)


@app.route("/api/replay")
def api_replay():
    force = request.args.get("reload") == "1"
    sync_replay_cache_from_disk(force_refresh=force)

    if not replay_cache["loaded"] or force:
        if replay_cache["error"] and not replay_cache["loading"]:
            err_msg = replay_cache["error"]
            replay_cache["error"] = None
            return jsonify({"error": err_msg}), 502
        if not replay_cache["loading"]:
            threading.Thread(target=prepare_replay_session, args=(force,), daemon=True).start()
        return jsonify({
            "loading": True,
            "message": replay_cache["progress"]
        }), 202

    avail_dates = replay_cache["available_dates"]
    req_date = request.args.get("date")
    selected_date = req_date if req_date in avail_dates else avail_dates[0]

    # Collect timestamps from first available stock on selected_date (O(1) instead of scanning 218 DFs)
    timestamps = []
    for df in replay_cache["data_by_sym"].values():
        day_df = df[df.index.strftime("%Y-%m-%d") == selected_date]
        if len(day_df) >= 20:
            timestamps = sorted(ts for ts in day_df.index if dtime(9, 15) <= ts.time() <= dtime(15, 25))
            break

    if not timestamps:
        return jsonify({"error": f"No intraday bars found for {selected_date}"}), 404

    total_bars = len(timestamps)
    step = int(request.args.get("step", total_bars - 1))
    step = max(0, min(step, total_bars - 1))

    memo_key = (selected_date, step)
    if memo_key in replay_cache["step_memo"]:
        return jsonify(replay_cache["step_memo"][memo_key])

    cutoff_ts = timestamps[step]
    obs_at_bar = []
    for clean_sym, df in replay_cache["data_by_sym"].items():
        sliced = df[df.index <= cutoff_ts]
        obs_at_bar.extend(detect_5m_order_blocks_at_slice(clean_sym, sliced))

    obs_at_bar.sort(key=lambda x: (x["status"] != "RETESTING", x["distancePct"]))

    response_payload = {
        "status": f"REPLAY ({selected_date})",
        "date": selected_date,
        "available_dates": avail_dates,
        "step": step,
        "total_bars": total_bars,
        "bar_time_ist": cutoff_ts.strftime("%H:%M:%S"),
        "scanned_count": len(replay_cache["data_by_sym"]),
        "active_obs": obs_at_bar
    }
    replay_cache["step_memo"][memo_key] = response_payload
    return jsonify(response_payload)


@app.route("/api/candles")
def api_candles():
    symbol = request.args.get("symbol", "").strip().upper()
    cutoff = request.args.get("cutoff", "")
    ob_ts = request.args.get("ob_ts", "")
    req_date = request.args.get("date", "").strip()

    sync_replay_cache_from_disk(force_refresh=False)

    df = replay_cache["live_data_by_sym"].get(symbol)
    if df is None:
        df = replay_cache["data_by_sym"].get(symbol)

    if df is None and symbol:
        raw = yf.download(f"{symbol}.NS", period="5d", interval="5m", threads=False, progress=False)
        if not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            if raw.index.tz is None:
                raw.index = raw.index.tz_localize("UTC").tz_convert(IST)
            else:
                raw.index = raw.index.tz_convert(IST)
            df = trim_incomplete_live_bar(raw.dropna())

    if df is None or df.empty:
        return jsonify({"candles": []})

    sliced = df.copy()
    if cutoff:
        try:
            cutoff_dt = pd.Timestamp(cutoff)
            sliced = sliced[sliced.index <= cutoff_dt]
        except Exception:
            pass

    if sliced.empty:
        return jsonify({"candles": []})

    target_day_str = req_date if req_date else sliced.index[-1].strftime("%Y-%m-%d")
    same_day_df = sliced[sliced.index.strftime("%Y-%m-%d") == target_day_str]
    if same_day_df.empty:
        same_day_df = sliced[sliced.index.date == sliced.index[-1].date()]

    df_lower = same_day_df.rename(columns={
        "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"
    })
    vw_series = compute_vwap(df_lower)

    candles = []
    for ts, row in same_day_df.iterrows():
        iso = ts.isoformat()
        v_val = None
        if vw_series is not None and not pd.isna(vw_series.loc[ts]):
            v_val = round(float(vw_series.loc[ts]), 2)
        candles.append({
            "time": ts.strftime("%H:%M"),
            "date": ts.strftime("%d %b"),
            "iso": iso,
            "open": round(float(row["Open"]), 2),
            "high": round(float(row["High"]), 2),
            "low": round(float(row["Low"]), 2),
            "close": round(float(row["Close"]), 2),
            "volume": int(row["Volume"]),
            "vwap": v_val,
            "isObCandle": (iso == ob_ts)
        })

    return jsonify({"symbol": symbol, "date": target_day_str, "candles": candles})


if __name__ == "__main__":
    print(f"5m OB Scanner & Replay Server running at http://0.0.0.0:{PORT}", flush=True)
    app.run(host="0.0.0.0", port=PORT, debug=False)