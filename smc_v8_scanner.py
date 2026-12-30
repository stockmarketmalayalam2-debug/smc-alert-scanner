import json
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import requests
import yfinance as yf

# ================= CONFIG =================
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

STATE_FILE = "active_zones.json"
MIN_SCORE = 8                  # Only track & alert 8+ and 10 setups
ALERT_MODE = "TWO_STAGE"       # "TWO_STAGE" (going to mitigation + mitigated) or "MITIGATED_ONLY"
APPROACH_BUFFER_PCT = 0.0015   # ~0.15% buffer before zone edge
MAX_TRACKED_AGE_BARS = 120     # Expire old unmitigated zones after 120 bars

GLOBAL_SYMBOLS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X",
    "NZDUSD=X", "USDCAD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X",
    "GC=F", "^GSPC", "^DJI", "BTC-USD"
]

NSE_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "INFY.NS", "SBIN.NS", "BHARTIARTL.NS"
]

IST = ZoneInfo("Asia/Kolkata")


def in_nse_window() -> bool:
    now_ist = datetime.now(IST)
    if now_ist.weekday() >= 5:
        return False
    mins = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 30) <= mins <= (11 * 60)


def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {"zones": []}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("zones"), list):
                return data
    except Exception as e:
        print(f"[WARN] Could not load {STATE_FILE}: {e}")
    return {"zones": []}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def send_telegram(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[ERROR] Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "disable_web_page_preview": True,
    }
    try:
        r = requests.post(url, json=payload, timeout=15)
        ok = r.status_code == 200 and r.json().get("ok", False)
        if not ok:
            print(f"[ERROR] Telegram send failed ({r.status_code}): {r.text}")
        return ok
    except Exception as e:
        print(f"[ERROR] Telegram exception: {e}")
        return False


def qualifies_score(score: int) -> bool:
    return score >= MIN_SCORE


def detect_new_zones(symbol: str, df) -> list[dict]:
    """
    Detects unmitigated 5m SMC zones (sweep + BOS/displacement + OB/FVG)
    and scores them out of 10. Only returns zones with score >= MIN_SCORE (8+ / 10).
    """
    if df is None or len(df) < 30:
        return []

    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    opens = df["Open"].values.astype(float)
    closes = df["Close"].values.astype(float)
    vols = df["Volume"].values.astype(float)

    n = len(df)
    i = n - 2  # last closed candle
    prev_high = max(highs[i - 20 : i - 2])
    prev_low = min(lows[i - 20 : i - 2])

    avg_vol = sum(vols[i - 20 : i]) / 20 if sum(vols[i - 20 : i]) > 0 else 1.0
    vol_spike = vols[i] >= avg_vol * 1.3

    zones = []
    ts_id = str(df.index[i])

    # Bearish setup: sweep high + displacement down + bearish FVG
    swept_high = highs[i - 1] > prev_high and closes[i - 1] < prev_high
    bear_fvg = highs[i] < lows[i - 2]
    bear_bos = closes[i] < min(lows[i - 5 : i])

    if swept_high or (bear_bos and bear_fvg):
        score = 6
        if swept_high:
            score += 2
        if bear_bos:
            score += 1
        if bear_fvg:
            score += 1
        if vol_spike and score < 10:
            score = min(10, score + 1)

        if qualifies_score(score):
            z_low = min(opens[i - 1], closes[i - 1], highs[i])
            z_high = max(highs[i - 1], lows[i - 2])
            zones.append({
                "id": f"{symbol}_BEAR_{ts_id}",
                "symbol": symbol,
                "direction": "SHORT",
                "low": round(float(z_low), 6),
                "high": round(float(z_high), 6),
                "score": score,
                "age_bars": 0,
                "approached_alerted": False,
                "mitigated_alerted": False,
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

    # Bullish setup: sweep low + displacement up + bullish FVG
    swept_low = lows[i - 1] < prev_low and closes[i - 1] > prev_low
    bull_fvg = lows[i] > highs[i - 2]
    bull_bos = closes[i] > max(highs[i - 5 : i])

    if swept_low or (bull_bos and bull_fvg):
        score = 6
        if swept_low:
            score += 2
        if bull_bos:
            score += 1
        if bull_fvg:
            score += 1
        if vol_spike and score < 10:
            score = min(10, score + 1)

        if qualifies_score(score):
            z_low = min(lows[i - 1], highs[i - 2])
            z_high = max(opens[i - 1], closes[i - 1], lows[i])
            zones.append({
                "id": f"{symbol}_BULL_{ts_id}",
                "symbol": symbol,
                "direction": "LONG",
                "low": round(float(z_low), 6),
                "high": round(float(z_high), 6),
                "score": score,
                "age_bars": 0,
                "approached_alerted": False,
                "mitigated_alerted": False,
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

    return zones


def check_mitigations(state: dict, market_data: dict) -> tuple[int, int]:
    approaching_hits = 0
    mitigation_hits = 0
    kept_zones = []

    for zone in state.get("zones", []):
        score = int(zone.get("score", 0))
        if not qualifies_score(score):
            continue

        if zone.get("status") == "mitigated":
            continue

        zone["age_bars"] = int(zone.get("age_bars", 0)) + 1
        if zone["age_bars"] > MAX_TRACKED_AGE_BARS:
            continue

        symbol = zone["symbol"]
        df = market_data.get(symbol)
        if df is None or len(df) == 0:
            kept_zones.append(zone)
            continue

        last = df.iloc[-1]
        cur_high = float(last["High"])
        cur_low = float(last["Low"])
        cur_close = float(last["Close"])

        z_low = float(zone["low"])
        z_high = float(zone["high"])
        zone_size = max(z_high - z_low, 0.0)
        pad = (zone_size * 0.25) + (z_high * APPROACH_BUFFER_PCT)

        approaching = (cur_low <= z_high + pad) and (cur_high >= z_low - pad)
        mitigated = (cur_low <= z_high) and (cur_high >= z_low)

        if ALERT_MODE == "TWO_STAGE" and approaching and not zone.get("approached_alerted"):
            msg = (
                f"🟡 GOING TO MITIGATION (Score {score}/10)\n"
                f"Symbol: {symbol}\n"
                f"Direction: {zone['direction']}\n"
                f"Zone: {z_low:.5f} – {z_high:.5f}\n"
                f"Price: {cur_close:.5f}\n"
                f"Check 1m CHoCH confirmation."
            )
            if send_telegram(msg):
                zone["approached_alerted"] = True
                approaching_hits += 1

        if mitigated and not zone.get("mitigated_alerted"):
            msg = (
                f"🔴 MITIGATION ALERT (Score {score}/10)\n"
                f"Symbol: {symbol}\n"
                f"Direction: {zone['direction']}\n"
                f"Zone: {z_low:.5f} – {z_high:.5f}\n"
                f"Price: {cur_close:.5f}\n"
                f"Zone tapped — look for entry confirmation."
            )
            if send_telegram(msg):
                zone["mitigated_alerted"] = True
                zone["approached_alerted"] = True
                zone["status"] = "mitigated"
                mitigation_hits += 1
                continue  # Remove after mitigation alert is sent

        kept_zones.append(zone)

    state["zones"] = kept_zones
    return approaching_hits, mitigation_hits


def main() -> None:
    symbols = list(GLOBAL_SYMBOLS)
    if in_nse_window():
        symbols.extend(NSE_SYMBOLS)
        print("[INFO] Inside NSE window (9:30–11:00 AM IST): scanning Global + NSE.")
    else:
        print("[INFO] Outside NSE window: scanning Global symbols only.")

    state = load_state()
    existing_ids = {z["id"] for z in state.get("zones", [])}
    market_data = {}

    for sym in symbols:
        try:
            df = yf.download(sym, period="5d", interval="5m", progress=False, auto_adjust=False)
            if df is None or df.empty:
                continue
            if hasattr(df.columns, "levels"):
                df.columns = df.columns.get_level_values(0)
            market_data[sym] = df

            for z in detect_new_zones(sym, df):
                if z["id"] not in existing_ids:
                    state["zones"].append(z)
                    existing_ids.add(z["id"])
                    print(f"[NEW ZONE] {z['symbol']} {z['direction']} score={z['score']}")
        except Exception as e:
            print(f"[WARN] Failed {sym}: {e}")

    approaching_hits, mitigation_hits = check_mitigations(state, market_data)
    save_state(state)

    print(
        f"[DONE] tracked_8_plus_zones={len(state['zones'])} "
        f"approaching_hits={approaching_hits} mitigation_hits={mitigation_hits}"
    )


if __name__ == "__main__":
    main()
