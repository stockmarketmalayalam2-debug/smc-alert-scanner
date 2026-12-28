import os
import json
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone, timedelta

# ============================================================================
# 1. CONFIG & WATCHLISTS
# ============================================================================
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

STATE_FILE = "sent_alerts_v8.json"
IST = timezone(timedelta(hours=5, minutes=30))

# 24/7 Markets (20 pairs: Forex, Gold, Indices, BTC)
GLOBAL_WATCHLIST = [
    ("EURUSD=X", "EURUSD"),
    ("GBPUSD=X", "GBPUSD"),
    ("USDCHF=X", "USDCHF"),
    ("USDCAD=X", "USDCAD"),
    ("USDJPY=X", "USDJPY"),
    ("AUDUSD=X", "AUDUSD"),
    ("NZDUSD=X", "NZDUSD"),
    ("EURGBP=X", "EURGBP"),
    ("EURJPY=X", "EURJPY"),
    ("GBPJPY=X", "GBPJPY"),
    ("NZDJPY=X", "NZDJPY"),
    ("AUDNZD=X", "AUDNZD"),
    ("EURAUD=X", "EURAUD"),
    ("GBPAUD=X", "GBPAUD"),
    ("EURCAD=X", "EURCAD"),
    ("GBPCAD=X", "GBPCAD"),
    ("GC=F",     "XAUUSD"),
    ("^GSPC",    "SP500"),
    ("^DJI",     "US30"),
    ("BTC-USD",  "BTCUSD"),
]

# Indian NSE F&O (Scanned only 9:30 AM - 11:00 AM IST, Mon-Fri)
NSE_WATCHLIST = [
    ("RELIANCE.NS",   "RELIANCE"),
    ("HDFCBANK.NS",   "HDFCBANK"),
    ("ICICIBANK.NS",  "ICICIBANK"),
    ("INFY.NS",       "INFY"),
    ("TCS.NS",        "TCS"),
    ("SBIN.NS",       "SBIN"),
    ("TATAMOTORS.NS", "TATAMOTORS"),
]

# Scoring Thresholds (Balanced v8.3 Engine)
A_MIN = 6
A_PLUS_MIN = 8
SW_LEN = 4
DISP_ATR_MULT = 0.8
FVG_MIN_ATR = 0.08
MAX_SW_BARS = 25
DR_LOOKBACK = 40

# ============================================================================
# 2. HELPERS
# ============================================================================
def is_nse_window():
    now = datetime.now(IST)
    if now.weekday() >= 5:  # Sat/Sun
        return False
    mins = now.hour * 60 + now.minute
    return (9 * 60 + 30) <= mins <= (11 * 60)

def is_killzone(label):
    """London (12:30-15:30 IST) & NY (18:30-21:30 IST) Killzones, or NSE window."""
    now = datetime.now(IST)
    mins = now.hour * 60 + now.minute
    if label in [x[1] for x in NSE_WATCHLIST]:
        return (9 * 60 + 30) <= mins <= (11 * 60)
    london_kz = (12 * 60 + 30) <= mins <= (15 * 60 + 30)
    ny_kz = (18 * 60 + 30) <= mins <= (21 * 60 + 30)
    return london_kz or ny_kz

def fmt_price(val, label):
    if label in ("XAUUSD", "SP500", "US30", "BTCUSD"):
        return f"{val:.2f}"
    if "JPY" in label:
        return f"{val:.3f}"
    return f"{val:.5f}"

def to_ist_str(ts):
    try:
        dt = pd.Timestamp(ts)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        return dt.tz_convert(IST).strftime("%d %b %H:%M IST")
    except Exception:
        return datetime.now(IST).strftime("%d %b %H:%M IST")

def send_telegram(text):
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram secrets missing:", text)
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        r.raise_for_status()
    except Exception as e:
        print("Telegram error:", e)

def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def save_state(state):
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f)
    except Exception as e:
        print("State save error:", e)

def calc_atr(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def fetch_tf(ticker, interval, period):
    try:
        df = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False)
        if df is None or df.empty or len(df) < 30:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        return df
    except Exception:
        return None

# ============================================================================
# 3. SMC v8.3 CORE ENGINE (UNMITIGATED + MANDATORY SWEEP + BOS + DISP/FVG)
# ============================================================================
def analyze_tf(df, sw_len=SW_LEN):
    """Returns (bias, dr_eq, last_atr, dr_high, dr_low, latest_zone_dict_or_None)."""
    if df is None or len(df) < max(sw_len * 2 + 5, 25):
        return 0, None, None, None, None, None

    highs = df["High"].values
    lows = df["Low"].values
    opens = df["Open"].values
    closes = df["Close"].values
    times = df.index
    atr_arr = calc_atr(df, 14).values

    n = len(df)
    dr_lb = min(DR_LOOKBACK, n)
    dr_high = float(np.max(highs[-dr_lb:]))
    dr_low = float(np.min(lows[-dr_lb:]))
    dr_eq = float((dr_high + dr_low) * 0.5)
    last_atr = float(atr_arr[-1]) if not np.isnan(atr_arr[-1]) else 0.0

    ph_lvl = None
    pl_lvl = None
    ph_brk = False
    pl_brk = False
    ph_sw = False
    pl_sw = False
    bias = 0
    last_bull_sw = None
    last_bear_sw = None
    last_bull_fvg = None
    last_bear_fvg = None
    latest_zone = None

    for i in range(n):
        if i >= sw_len * 2:
            p_idx = i - sw_len
            win_h = highs[p_idx - sw_len : p_idx + sw_len + 1]
            win_l = lows[p_idx - sw_len : p_idx + sw_len + 1]
            if highs[p_idx] == np.max(win_h):
                ph_lvl = highs[p_idx]
                ph_brk = False
                ph_sw = False
            if lows[p_idx] == np.min(win_l):
                pl_lvl = lows[p_idx]
                pl_brk = False
                pl_sw = False

        atr_v = atr_arr[i] if not np.isnan(atr_arr[i]) else None

        if i >= 2 and atr_v is not None and atr_v > 0:
            if lows[i] > highs[i - 2] and (lows[i] - highs[i - 2]) >= FVG_MIN_ATR * atr_v:
                last_bull_fvg = i
            if highs[i] < lows[i - 2] and (lows[i - 2] - highs[i]) >= FVG_MIN_ATR * atr_v:
                last_bear_fvg = i

        if i == 0:
            continue

        # Liquidity Sweeps
        if pl_lvl is not None and not pl_sw:
            if (lows[i] < pl_lvl and closes[i] > pl_lvl) or (lows[i - 1] < pl_lvl and closes[i - 1] <= pl_lvl and closes[i] > pl_lvl):
                pl_sw = True
                last_bull_sw = i
        if ph_lvl is not None and not ph_sw:
            if (highs[i] > ph_lvl and closes[i] < ph_lvl) or (highs[i - 1] > ph_lvl and closes[i - 1] >= ph_lvl and closes[i] < ph_lvl):
                ph_sw = True
                last_bear_sw = i

        b0 = abs(closes[i] - opens[i])
        b1 = abs(closes[i - 1] - opens[i - 1])
        b2 = abs(closes[i - 2] - opens[i - 2]) if i >= 2 else b0
        max_body3 = max(b0, b1, b2)
        m_lb = min(i, 12)

        # Bullish BOS -> Demand
        if ph_lvl is not None and not ph_brk and closes[i] > ph_lvl and closes[i - 1] <= ph_lvl:
            ph_brk = True
            bias = 1
            o_off = 0
            found = False
            ref_low = lows[i]
            for off in range(m_lb + 1):
                if closes[i - off] < opens[i - off] and (not found or lows[i - off] < ref_low):
                    ref_low = lows[i - off]
                    o_off = off
                    found = True
            if not found:
                for off in range(m_lb + 1):
                    if lows[i - off] < ref_low:
                        ref_low = lows[i - off]
                        o_off = off
            o_bar = i - o_off
            disp_ok = (
                atr_v is not None and max_body3 >= DISP_ATR_MULT * atr_v
                and closes[i] > opens[i]
                and last_bull_fvg is not None and last_bull_fvg >= o_bar and (i - last_bull_fvg) <= MAX_SW_BARS
            )
            sw_ok = last_bull_sw is not None and (i - last_bull_sw) <= MAX_SW_BARS
            latest_zone = {
                "dir": 1,
                "top": float(highs[o_bar]),
                "bot": float(lows[o_bar]),
                "bos_idx": i,
                "time": str(times[o_bar]),
                "bos_time": times[i],
                "disp_ok": disp_ok,
                "sw_ok": sw_ok,
                "bos_bar_age": (n - 1) - i,
                "trigger": "SSL+BOS",
            }
            last_bull_sw = None

        # Bearish BOS -> Supply
        if pl_lvl is not None and not pl_brk and closes[i] < pl_lvl and closes[i - 1] >= pl_lvl:
            pl_brk = True
            bias = -1
            o_off = 0
            found = False
            ref_hi = highs[i]
            for off in range(m_lb + 1):
                if closes[i - off] > opens[i - off] and (not found or highs[i - off] > ref_hi):
                    ref_hi = highs[i - off]
                    o_off = off
                    found = True
            if not found:
                for off in range(m_lb + 1):
                    if highs[i - off] > ref_hi:
                        ref_hi = highs[i - off]
                        o_off = off
            o_bar = i - o_off
            disp_ok = (
                atr_v is not None and max_body3 >= DISP_ATR_MULT * atr_v
                and closes[i] < opens[i]
                and last_bear_fvg is not None and last_bear_fvg >= o_bar and (i - last_bear_fvg) <= MAX_SW_BARS
            )
            sw_ok = last_bear_sw is not None and (i - last_bear_sw) <= MAX_SW_BARS
            latest_zone = {
                "dir": -1,
                "top": float(highs[o_bar]),
                "bot": float(lows[o_bar]),
                "bos_idx": i,
                "time": str(times[o_bar]),
                "bos_time": times[i],
                "disp_ok": disp_ok,
                "sw_ok": sw_ok,
                "bos_bar_age": (n - 1) - i,
                "trigger": "BSL+BOS",
            }
            last_bear_sw = None

    # Check if latest_zone is still UNMITIGATED after BOS bar
    if latest_zone is not None:
        unmitigated = True
        start_check = latest_zone["bos_idx"] + 1
        for k in range(start_check, n):
            if latest_zone["dir"] == 1:
                # Demand mitigated if price drops into or below zone top
                if lows[k] <= latest_zone["top"]:
                    unmitigated = False
                    break
            else:
                # Supply mitigated if price rises into or above zone bottom
                if highs[k] >= latest_zone["bot"]:
                    unmitigated = False
                    break
        latest_zone["unmitigated"] = unmitigated

    return bias, dr_eq, last_atr, dr_high, dr_low, latest_zone

def htf_sync(tf_name, direction, b1d, b4h, b1h):
    if tf_name in ("1D", "4H"):
        return direction == b1d
    elif tf_name == "1H":
        return direction == b1d and direction == b4h
    else:
        return direction == b4h and direction == b1h

def scan_symbol(yf_ticker, label, state):
    df_1d = fetch_tf(yf_ticker, "1d", "1y")
    df_1h = fetch_tf(yf_ticker, "1h", "60d")
    df_15 = fetch_tf(yf_ticker, "15m", "15d")
    df_5  = fetch_tf(yf_ticker, "5m", "5d")

    if df_1h is None or df_15 is None or df_5 is None:
        return

    df_4h = df_1h.resample("4h").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last"
    }).dropna()

    b1d, _, _, _, _, _                = analyze_tf(df_1d)
    b4h, _, _, _, _, _                = analyze_tf(df_4h)
    b1h, eq1h, atr1h, dh1h, dl1h, z1h = analyze_tf(df_1h)
    b15, _, atr15, dh15, dl15, z15    = analyze_tf(df_15)
    b5,  _, atr5, dh5, dl5, z5        = analyze_tf(df_5)

    kz_ok = is_killzone(label)

    for tf_name, z, atr_v, dr_h, dr_l in [
        ("1H", z1h, atr1h, dh1h, dl1h),
        ("15m", z15, atr15, dh15, dl15),
        ("5m", z5, atr5, dh5, dl5),
    ]:
        if not z or z["bos_bar_age"] > 6:
            continue

        # MANDATORY GATES: Liquidity Sweep + Unmitigated Zone
        if not z["sw_ok"]:
            continue
        if not z.get("unmitigated", False):
            continue

        mid = (z["top"] + z["bot"]) * 0.5
        sync_ok = htf_sync(tf_name, z["dir"], b1d, b4h, b1h)

        # MANDATORY HTF SYNC GATE
        if not sync_ok:
            continue

        pd_ok = (eq1h is not None) and ((z["dir"] == 1 and mid < eq1h) or (z["dir"] == -1 and mid > eq1h))

        # 10-point scoring (v8.3 criteria + KZ bonus)
        score = (
            (2 if z["disp_ok"] else 0)
            + (2 if z["sw_ok"] else 0)
            + (2 if sync_ok else 0)
            + (2 if pd_ok else 0)
            + (2 if kz_ok else 0)
        )

        if score < A_MIN:
            continue

        key = f"{label}_{tf_name}_{z['dir']}_{z['time']}"
        if state.get(key):
            continue
        state[key] = True

        # Entry, SL, TP, R:R calculation
        buffer = (atr_v * 0.25) if (atr_v and atr_v > 0) else (z["top"] - z["bot"]) * 0.2
        if z["dir"] == 1:
            side = "LONG"
            sl = z["bot"] - buffer
            risk = max(mid - sl, 1e-8)
            tp = dr_h if (dr_h is not None and dr_h > mid + risk * 1.5) else (mid + risk * 3.0)
            rr = (tp - mid) / risk
            pd_label = "Discount"
        else:
            side = "SHORT"
            sl = z["top"] + buffer
            risk = max(sl - mid, 1e-8)
            tp = dr_l if (dr_l is not None and dr_l < mid - risk * 1.5) else (mid - risk * 3.0)
            rr = (mid - tp) / risk
            pd_label = "Premium"

        if score >= A_PLUS_MIN:
            header = f"🔥🔥 <b>{score}/10 (8+ HIGH CONVICTION)</b>"
        else:
            header = f"🔥 <b>{score}/10 (6+ A+ SETUP)</b>"

        bias_str = lambda b: "BULL" if b == 1 else "BEAR" if b == -1 else "NEUT"
        bar_time_ist = to_ist_str(z["bos_time"])

        msg = (
            f"{header}\n"
            f"<b>{label} {tf_name} — {side}</b>\n"
            f"<i>SWEEP + BOS CONFIRMED</i>\n\n"
            f"Zone: <code>{fmt_price(z['bot'], label)} – {fmt_price(z['top'], label)}</code>\n"
            f"Status: <b>UNMITIGATED ✅</b>\n"
            f"50% EQ Entry: <code>{fmt_price(mid, label)}</code>\n"
            f"SL: <code>{fmt_price(sl, label)}</code> | TP: <code>{fmt_price(tp, label)}</code> (<b>{rr:.1f}R</b>)\n"
            f"Trigger: <b>{z['trigger']}</b>\n"
            f"Checks: {'✅' if sync_ok else '❌'} HTF Sync | "
            f"{'✅' if z['disp_ok'] else '❌'} Disp+FVG | "
            f"{'✅' if pd_ok else '❌'} {pd_label} | "
            f"{'✅' if kz_ok else '❌'} KZ/Session\n"
            f"Bias: 1D {bias_str(b1d)} | 4H {bias_str(b4h)} | 1H {bias_str(b1h)}\n"
            f"Bar Time: {bar_time_ist}\n\n"
            f"<i>Note: Verify live chart structure & price before entry.</i>"
        )
        send_telegram(msg)

def main():
    state = load_state()
    targets = list(GLOBAL_WATCHLIST)
    if is_nse_window():
        targets.extend(NSE_WATCHLIST)
        print("NSE F&O window active — scanning NSE + Global.")
    else:
        print("Outside NSE window — scanning Global only.")

    for yf_ticker, label in targets:
        print(f"Scanning {label}...")
        scan_symbol(yf_ticker, label, state)

    save_state(state)
    print("Scan complete.")

if __name__ == "__main__":
    main()
