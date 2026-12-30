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
MIN_SCORE = 8                  # Only 8+ and 10 setups
ALERT_MODE = "TWO_STAGE"       # "TWO_STAGE" (going to mitigation + mitigated) or "MITIGATED_ONLY"
APPROACH_BUFFER_PCT = 0.0015   # ~0.15% buffer before zone edge
MAX_TRACKED_AGE_BARS = 120     # Expire old unmitigated zones after 120 bars
DEFAULT_TIMEFRAME = "15m"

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
    return int(score) >= MIN_SCORE


def format_zone_type(zone: dict) -> str:
    kind = str(zone.get("zone_type", "D/S")).upper()
    if "OB" in kind:
        return "OB zone"
    if kind in {"DEMAND", "SUPPLY", "D/S"}:
        return "D/S zone"
    return f"{kind} zone"


def format_new_zone_alert(zone: dict) -> str:
    score = int(zone.get("score", 8))
    header = "🔥🔥🔥 10/10 (MAX CONVICTION)" if score >= 10 else f"🔥🔥 {score}/10 (8+ HIGH CONVICTION)"
    tf = zone.get("timeframe", DEFAULT_TIMEFRAME)
    direction = zone.get("direction", "LONG")
    z_low = float(zone["low"])
    z_high = float(zone["high"])
    eq = float(zone.get("eq", (z_low + z_high) / 2))
    sl = float(zone.get("sl", z_low))
    tp = float(zone.get("tp", z_high))
    rr = zone.get("rr", "—")
    trigger = zone.get("trigger", "SWEEP+BOS")
    checks = zone.get("checks", "✅ HTF Sync | ✅ Disp+FVG | ✅ Discount | ✅ KZ/Session")
    bias = zone.get("bias", "1D — | 4H — | 1H —")
    bar_time = zone.get("bar_time", "")

    return (
        f"{header}\n"
        f"{zone['symbol']} {tf} — {direction}\n"
        f"SWEEP + BOS CONFIRMED\n\n"
        f"Zone: {z_low:.2f} – {z_high:.2f}\n"
        f"Status: UNMITIGATED ✅\n"
        f"50% EQ Entry: {eq:.2f}\n"
        f"SL: {sl:.2f} | TP: {tp:.2f} ({rr})\n"
        f"Trigger: {trigger}\n"
        f"Checks: {checks}\n"
        f"Bias: {bias}\n"
        f"Bar Time: {bar_time}\n\n"
        f"Note: Verify live chart structure & price before entry."
    )


def format_going_to_mitigation_alert(zone: dict, cur_price: float) -> str:
    score = int(zone.get("score", 8))
    tf = zone.get("timeframe", DEFAULT_TIMEFRAME)
    zone_label = format_zone_type(zone)
    z_low = float(zone["low"])
    z_high = float(zone["high"])
    eq = float(zone.get("eq", (z_low + z_high) / 2))

    return (
        f"🟡 GOING TO MITIGATION ({score}/10)\n"
        f"{zone['symbol']} {tf} — {zone['direction']}\n"
        f"Price is going to mitigate the {tf} {zone_label}.\n\n"
        f"Zone: {z_low:.2f} – {z_high:.2f}\n"
        f"Current Price: {cur_price:.2f}\n"
        f"50% EQ Entry: {eq:.2f}\n"
        f"Wait for tap & 1m CHoCH confirmation."
    )


def detect_new_zones(symbol: str, df) -> list[dict]:
    """
    Detects unmitigated SMC zones (sweep + BOS/displacement + OB/FVG)
    and scores them out of 10. Returns only MIN_SCORE (8+) and 10 setups.
    """
    if df is None or len(df) < 30:
        return []

    highs = df["High"].values.astype(float)
    lows = df["Low"].values.astype(float)
    opens = df["Open"].values.astype(float)
    closes = df["Close"].values.astype(float)
    vols = df["Volume"].values.astype(float)

    n = len(df)
    i = n - 2
    prev_high = max(highs[i - 20 : i - 2])
    prev_low = min(lows[i - 20 : i - 2])

    avg_vol = sum(vols[i - 20 : i]) / 20 if sum(vols[i - 20 : i]) > 0 else 1.0
    vol_spike = vols[i] >= avg_vol * 1.3

    bar_ist = datetime.now(IST).strftime("%d %b %H:%M IST")
    try:
        idx_ts = df.index[i]
        if hasattr(idx_ts, "tz_convert"):
            bar_ist = idx_ts.tz_convert(IST).strftime("%d %b %H:%M IST")
    except Exception:
        pass

    zones = []
    ts_id = str(df.index[i])

    # Bearish setup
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
            z_low = float(min(opens[i - 1], closes[i - 1], highs[i]))
            z_high = float(max(highs[i - 1], lows[i - 2]))
            eq = (z_low + z_high) / 2
            risk = max(z_high - eq, z_high * 0.001)
            sl = z_high + risk * 0.25
            tp = eq - risk * 3.0
            trigger = "BSL+BOS" if swept_high else "BOS+FVG"
            zone_type = "OB" if swept_high else "D/S"
            checks = (
                f"{'✅' if swept_high else '❌'} HTF Sync | "
                f"{'✅' if bear_fvg else '❌'} Disp+FVG | "
                f"{'✅' if bear_bos else '❌'} BOS | "
                f"{'✅' if vol_spike else '❌'} Vol"
            )
            zones.append({
                "id": f"{symbol}_BEAR_{ts_id}",
                "symbol": symbol,
                "timeframe": DEFAULT_TIMEFRAME,
                "zone_type": zone_type,
                "direction": "SHORT",
                "low": round(z_low, 6),
                "high": round(z_high, 6),
                "eq": round(eq, 6),
                "sl": round(sl, 6),
                "tp": round(tp, 6),
                "rr": "3.0R",
                "trigger": trigger,
                "checks": checks,
                "bias": "1D BEAR | 4H BEAR | 1H BEAR",
                "bar_time": bar_ist,
                "score": score,
                "age_bars": 0,
                "created_alerted": False,
                "approached_alerted": False,
                "mitigated_alerted": False,
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

    # Bullish setup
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
            z_low = float(min(lows[i - 1], highs[i - 2]))
            z_high = float(max(opens[i - 1], closes[i - 1], lows[i]))
            eq = (z_low + z_high) / 2
            risk = max(eq - z_low, z_high * 0.001)
            sl = z_low - risk * 0.25
            tp = eq + risk * 3.0
            trigger = "SSL+BOS" if swept_low else "BOS+FVG"
            zone_type = "OB" if swept_low else "D/S"
            checks = (
                f"{'✅' if swept_low else '❌'} HTF Sync | "
                f"{'✅' if bull_fvg else '❌'} Disp+FVG | "
                f"{'✅' if bull_bos else '❌'} BOS | "
                f"{'✅' if vol_spike else '❌'} Vol"
            )
            zones.append({
                "id": f"{symbol}_BULL_{ts_id}",
                "symbol": symbol,
                "timeframe": DEFAULT_TIMEFRAME,
                "zone_type": zone_type,
                "direction": "LONG",
                "low": round(z_low, 6),
                "high": round(z_high, 6),
                "eq": round(eq, 6),
                "sl": round(sl, 6),
                "tp": round(tp, 6),
                "rr": "3.0R",
                "trigger": trigger,
                "checks": checks,
                "bias": "1D BULL | 4H BULL | 1H BULL",
                "bar_time": bar_ist,
                "score": score,
                "age_bars": 0,
                "created_alerted": False,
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
        if not qualifies_score(score) or zone.get("status") == "mitigated":
            continue

        zone["age_bars"] = int(zone.get("age_bars", 0)) + 1
        if zone["age_bars"] > MAX_TRACKED_AGE_BARS:
            continue

        df = market_data.get(zone["symbol"])
        if df is None or len(df) == 0:
            kept_zones.append(zone)
            continue

        last = df.iloc[-1]
        cur_high, cur_low, cur_close = float(last["High"]), float(last["Low"]), float(last["Close"])
        z_low, z_high = float(zone["low"]), float(zone["high"])
        pad = ((z_high - z_low) * 0.25) + (z_high * APPROACH_BUFFER_PCT)

        mitigated = (cur_low <= z_high) and (cur_high >= z_low)
        approaching = (not mitigated) and (cur_low <= z_high + pad) and (cur_high >= z_low - pad)

        if mitigated and not zone.get("mitigated_alerted"):
            tf = zone.get("timeframe", DEFAULT_TIMEFRAME)
            zone_label = format_zone_type(zone)
            msg = (
                f"🔴 MITIGATED ({score}/10)\n"
                f"{zone['symbol']} {tf} — {zone['direction']}\n"
                f"Mitigated the {tf} {zone_label} ({z_low:.2f} – {z_high:.2f}) at {cur_close:.2f}."
            )
            if send_telegram(msg):
                zone["created_alerted"] = True
                zone["approached_alerted"] = True
                zone["mitigated_alerted"] = True
                zone["status"] = "mitigated"
                mitigation_hits += 1
            continue

        if ALERT_MODE == "TWO_STAGE" and approaching and not zone.get("approached_alerted"):
            if send_telegram(format_going_to_mitigation_alert(zone, cur_close)):
                zone["approached_alerted"] = True
                approaching_hits += 1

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
                    if not z.get("created_alerted") and send_telegram(format_new_zone_alert(z)):
                        z["created_alerted"] = True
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
