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
ALERT_MODE = "TWO_STAGE"       # "TWO_STAGE" or "MITIGATED_ONLY"
APPROACH_BUFFER_PCT = 0.0015   # ~0.15% buffer before zone edge
MAX_TRACKED_AGE_BARS = 120
DEFAULT_TIMEFRAME = "5m"       # Matches yfinance interval="5m"
REQUIRE_HTF_ALIGNMENT = True   # Blocks counter-trend alerts vs 1H/4H

# 20 Global Pairs / Instruments
GLOBAL_SYMBOLS = [
    "EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X",
    "NZDUSD=X", "USDCAD=X", "EURGBP=X", "EURJPY=X", "GBPJPY=X",
    "AUDJPY=X", "CADJPY=X", "CHFJPY=X", "EURAUD=X", "EURCHF=X",
    "GBPCHF=X", "AUDCHF=X", "XAUUSD=X", "^GSPC", "^DJI",
]

# NSE F&O / Stocks (Mon-Fri 09:30 - 11:00 IST)
NSE_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "INFY.NS", "SBIN.NS", "BHARTIARTL.NS",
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


def fmt_price(symbol: str, value: float) -> str:
    s = symbol.upper()
    if "JPY" in s:
        return f"{value:.3f}"
    if "=X" in s:
        return f"{value:.5f}"
    return f"{value:.2f}"


def _bias_from_df(df, lookback: int = 20) -> str:
    if df is None or len(df) < lookback + 2:
        return "NEUTRAL"
    closes = df["Close"].values.astype(float)
    sma = sum(closes[-lookback:]) / lookback
    if closes[-1] > sma * 1.0005:
        return "BULL"
    if closes[-1] < sma * 0.9995:
        return "BEAR"
    return "NEUTRAL"


def get_htf_bias(symbol: str) -> dict:
    biases = {"1D": "NEUTRAL", "4H": "NEUTRAL", "1H": "NEUTRAL"}
    try:
        d1 = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=False)
        if d1 is not None and not d1.empty:
            if hasattr(d1.columns, "levels"):
                d1.columns = d1.columns.get_level_values(0)
            biases["1D"] = _bias_from_df(d1, 20)

        h1 = yf.download(symbol, period="1mo", interval="1h", progress=False, auto_adjust=False)
        if h1 is not None and not h1.empty:
            if hasattr(h1.columns, "levels"):
                h1.columns = h1.columns.get_level_values(0)
            biases["1H"] = _bias_from_df(h1, 24)
            h4 = h1.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
            biases["4H"] = _bias_from_df(h4, 15)
    except Exception as e:
        print(f"[WARN] HTF bias failed for {symbol}: {e}")
    return biases


def is_htf_aligned(direction: str, htf: dict) -> bool:
    if not REQUIRE_HTF_ALIGNMENT:
        return True
    if direction == "LONG":
        return htf.get("1H") != "BEAR" and htf.get("4H") != "BEAR"
    if direction == "SHORT":
        return htf.get("1H") != "BULL" and htf.get("4H") != "BULL"
    return True


def format_zone_type(zone: dict) -> str:
    kind = str(zone.get("zone_type", "D/S")).upper()
    return "OB zone" if "OB" in kind else "D/S zone"


def format_new_zone_alert(zone: dict) -> str:
    sym = zone["symbol"]
    score = int(zone.get("score", 8))
    header = "🔥🔥🔥 10/10 (MAX CONVICTION)" if score >= 10 else f"🔥🔥 {score}/10 (8+ HIGH CONVICTION)"
    tf = zone.get("timeframe", DEFAULT_TIMEFRAME)
    direction = zone.get("direction", "LONG")
    z_low, z_high = float(zone["low"]), float(zone["high"])
    eq = float(zone.get("eq", (z_low + z_high) / 2))
    sl = float(zone.get("sl", z_low))
    tp = float(zone.get("tp", z_high))
    rr = zone.get("rr", "3.0R")
    trigger = zone.get("trigger", "SWEEP+BOS")
    checks = zone.get("checks", "")
    bias = zone.get("bias", "1D — | 4H — | 1H —")
    bar_time = zone.get("bar_time", "")

    return (
        f"{header}\n"
        f"{sym} {tf} — {direction}\n"
        f"SWEEP + BOS CONFIRMED\n\n"
        f"Zone: {fmt_price(sym, z_low)} – {fmt_price(sym, z_high)}\n"
        f"Status: UNMITIGATED ✅\n"
        f"50% EQ Entry: {fmt_price(sym, eq)}\n"
        f"SL: {fmt_price(sym, sl)} | TP: {fmt_price(sym, tp)} ({rr})\n"
        f"Trigger: {trigger}\n"
        f"Checks: {checks}\n"
        f"Bias: {bias}\n"
        f"Bar Time: {bar_time}\n\n"
        f"Note: Verify live chart structure & price before entry."
    )


def format_going_to_mitigation_alert(zone: dict, cur_price: float) -> str:
    sym = zone["symbol"]
    score = int(zone.get("score", 8))
    tf = zone.get("timeframe", DEFAULT_TIMEFRAME)
    zone_label = format_zone_type(zone)
    z_low, z_high = float(zone["low"]), float(zone["high"])
    eq = float(zone.get("eq", (z_low + z_high) / 2))

    return (
        f"🟡 GOING TO MITIGATION ({score}/10)\n"
        f"{sym} {tf} — {zone['direction']}\n"
        f"Price is going to mitigate the {tf} {zone_label}.\n\n"
        f"Zone: {fmt_price(sym, z_low)} – {fmt_price(sym, z_high)}\n"
        f"Current Price: {fmt_price(sym, cur_price)}\n"
        f"50% EQ Entry: {fmt_price(sym, eq)}\n"
        f"Wait for tap & 1m CHoCH confirmation."
    )


def detect_new_zones(symbol: str, df, htf: dict) -> list[dict]:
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

    bias_str = f"1D {htf['1D']} | 4H {htf['4H']} | 1H {htf['1H']}"
    zones = []
    ts_id = str(df.index[i])

    # Bearish setup — requires Sweep + BOS + HTF alignment
    swept_high = highs[i - 1] > prev_high and closes[i - 1] < prev_high
    bear_fvg = highs[i] < lows[i - 2]
    bear_bos = closes[i] < min(lows[i - 5 : i])

    if swept_high and bear_bos and is_htf_aligned("SHORT", htf):
        score = 8 + (1 if bear_fvg else 0) + (1 if vol_spike else 0)
        if qualifies_score(score):
            z_low = float(min(opens[i - 1], closes[i - 1], highs[i]))
            z_high = float(max(highs[i - 1], lows[i - 2]))
            eq = (z_low + z_high) / 2
            risk = max(z_high - eq, z_high * 0.001)
            zones.append({
                "id": f"{symbol}_BEAR_{ts_id}",
                "symbol": symbol,
                "timeframe": DEFAULT_TIMEFRAME,
                "zone_type": "OB",
                "direction": "SHORT",
                "low": round(z_low, 6),
                "high": round(z_high, 6),
                "eq": round(eq, 6),
                "sl": round(z_high + risk * 0.25, 6),
                "tp": round(eq - risk * 3.0, 6),
                "rr": "3.0R",
                "trigger": "BSL+BOS",
                "checks": f"✅ Sweep | {'✅' if bear_fvg else '❌'} Disp+FVG | ✅ BOS | {'✅' if vol_spike else '❌'} Vol",
                "bias": bias_str,
                "bar_time": bar_ist,
                "score": score,
                "age_bars": 0,
                "just_created": True,
                "created_alerted": False,
                "approached_alerted": False,
                "mitigated_alerted": False,
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

    # Bullish setup — requires Sweep + BOS + HTF alignment
    swept_low = lows[i - 1] < prev_low and closes[i - 1] > prev_low
    bull_fvg = lows[i] > highs[i - 2]
    bull_bos = closes[i] > max(highs[i - 5 : i])

    if swept_low and bull_bos and is_htf_aligned("LONG", htf):
        score = 8 + (1 if bull_fvg else 0) + (1 if vol_spike else 0)
        if qualifies_score(score):
            z_low = float(min(lows[i - 1], highs[i - 2]))
            z_high = float(max(opens[i - 1], closes[i - 1], lows[i]))
            eq = (z_low + z_high) / 2
            risk = max(eq - z_low, z_high * 0.001)
            zones.append({
                "id": f"{symbol}_BULL_{ts_id}",
                "symbol": symbol,
                "timeframe": DEFAULT_TIMEFRAME,
                "zone_type": "OB",
                "direction": "LONG",
                "low": round(z_low, 6),
                "high": round(z_high, 6),
                "eq": round(eq, 6),
                "sl": round(z_low - risk * 0.25, 6),
                "tp": round(eq + risk * 3.0, 6),
                "rr": "3.0R",
                "trigger": "SSL+BOS",
                "checks": f"✅ Sweep | {'✅' if bull_fvg else '❌'} Disp+FVG | ✅ BOS | {'✅' if vol_spike else '❌'} Vol",
                "bias": bias_str,
                "bar_time": bar_ist,
                "score": score,
                "age_bars": 0,
                "just_created": True,
                "created_alerted": False,
                "approached_alerted": False,
                "mitigated_alerted": False,
                "status": "active",
                "created_at": datetime.now(timezone.utc).isoformat(),
            })

    return zones


def check_mitigations(state: dict, market_data: dict) -> tuple[int, int]:
    approaching_hits = mitigation_hits = 0
    kept_zones = []

    for zone in state.get("zones", []):
        score = int(zone.get("score", 0))
        if not qualifies_score(score) or zone.get("status") == "mitigated":
            continue

        zone["age_bars"] = int(zone.get("age_bars", 0)) + 1
        if zone["age_bars"] > MAX_TRACKED_AGE_BARS:
            continue

        if zone.get("just_created"):
            zone["just_created"] = False
            kept_zones.append(zone)
            continue

        sym = zone["symbol"]
        df = market_data.get(sym)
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
                f"{sym} {tf} — {zone['direction']}\n"
                f"Mitigated the {tf} {zone_label} "
                f"({fmt_price(sym, z_low)} – {fmt_price(sym, z_high)}) at {fmt_price(sym, cur_close)}."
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
    nse_active = in_nse_window()
    if nse_active:
        symbols.extend(NSE_SYMBOLS)
        print(f"[INFO] NSE window ACTIVE (09:30-11:00 IST): scanning {len(GLOBAL_SYMBOLS)} global + {len(NSE_SYMBOLS)} NSE.")
    else:
        print(f"[INFO] Outside NSE window: scanning {len(GLOBAL_SYMBOLS)} global pairs only.")

    state = load_state()
    existing_ids = {z["id"] for z in state.get("zones", [])}
    market_data = {}
    scanned_ok = 0

    for idx, sym in enumerate(symbols, start=1):
        try:
            df = yf.download(sym, period="5d", interval="5m", progress=False, auto_adjust=False)
            if df is None or df.empty:
                print(f"[SCAN] {idx}/{len(symbols)} {sym} -> NO DATA")
                continue
            if hasattr(df.columns, "levels"):
                df.columns = df.columns.get_level_values(0)
            market_data[sym] = df
            scanned_ok += 1
            last_close = float(df["Close"].iloc[-1])
            print(f"[SCAN] {idx}/{len(symbols)} {sym} -> OK (close={fmt_price(sym, last_close)})")

            htf = get_htf_bias(sym)
            for z in detect_new_zones(sym, df, htf):
                if z["id"] not in existing_ids:
                    z["just_created"] = True
                    if not z.get("created_alerted") and send_telegram(format_new_zone_alert(z)):
                        z["created_alerted"] = True
                    state["zones"].append(z)
                    existing_ids.add(z["id"])
                    print(f"[NEW ZONE] {z['symbol']} {z['direction']} score={z['score']}")
        except Exception as e:
            print(f"[SCAN] {idx}/{len(symbols)} {sym} -> ERR ({e})")

    approaching_hits, mitigation_hits = check_mitigations(state, market_data)
    save_state(state)

    print(
        f"[DONE] scanned={scanned_ok}/{len(symbols)} nse_active={nse_active} "
        f"tracked_8_plus_zones={len(state['zones'])} "
        f"approaching_hits={approaching_hits} mitigation_hits={mitigation_hits}"
    )


if __name__ == "__main__":
    main()
