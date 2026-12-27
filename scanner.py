import os
import json
import datetime
import pytz
import requests
import pandas as pd
import yfinance as yf
from nselib import capital_market

# ================= CONFIGURATION =================
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
EVENT_NAME = os.environ.get("EVENT_NAME", "")
EVENT_SCHEDULE = os.environ.get("EVENT_SCHEDULE", "")
IST = pytz.timezone("Asia/Kolkata")

# All 23 Forex, Indices & Gold Instruments
FOREX_INSTRUMENTS = {
    "US30": "YM=F",
    "NAS100": "NQ=F",
    "SP500": "ES=F",
    "XAUUSD": "GC=F",
    "GBPUSD": "GBPUSD=X",
    "NZDUSD": "NZDUSD=X",
    "AUDUSD": "AUDUSD=X",
    "EURUSD": "EURUSD=X",
    "USDCAD": "USDCAD=X",
    "USDJPY": "USDJPY=X",
    "EURJPY": "EURJPY=X",
    "AUDJPY": "AUDJPY=X",
    "GBPJPY": "GBPJPY=X",
    "GBPAUD": "GBPAUD=X",
    "GBPNZD": "GBPNZD=X",
    "EURAUD": "EURAUD=X",
    "NZDJPY": "NZDJPY=X",
    "EURGBP": "EURGBP=X",
    "EURNZD": "EURNZD=X",
    "GBPCAD": "GBPCAD=X",
    "AUDCHF": "AUDCHF=X",
    "USDCHF": "USDCHF=X",
    "GBPCHF": "GBPCHF=X",
}

# Fallback high-liquidity F&O stocks if NSE blocks cloud IP
FALLBACK_FNO = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "SBIN", "INFY", "TCS", "AXISBANK",
    "KOTAKBANK", "LT", "TMPV", "TATASTEEL", "BAJFINANCE", "MARUTI",
    "SUNPHARMA", "BHARTIARTL", "HINDALCO", "ADANIENT", "M&M", "INDUSINDBK", "DLF"
]

WATCHLIST_FILE = "nse_watchlist.json"
DELIVERY_THRESHOLD = 45.0    # Minimum previous-day Delivery %
VOL_SURGE_MULTIPLIER = 1.5   # Minimum BOS candle volume vs 20-bar avg

# ================= HELPERS =================
def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        print("Missing Telegram credentials. Message:\n", message)
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": message, "parse_mode": "HTML"}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if not r.ok:
            print(f"Telegram HTTP {r.status_code}: {r.text}")
    except Exception as e:
        print(f"Telegram Error: {e}")

def fmt_price(val, ticker):
    digits = 2 if ("=F" in ticker or "JPY" in ticker or ".NS" in ticker) else 5
    return round(float(val), digits)

def fetch_candles(ticker, interval="15m", period="5d"):
    try:
        df = yf.download(
            ticker, period=period, interval=interval, progress=False, auto_adjust=False
        )
        if df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return df
    except Exception as e:
        print(f"Fetch error ({ticker} {interval}): {e}")
        return None

# ================= SMC CORE LOGIC =================
def get_htf_bias(ticker, interval="1h"):
    df = fetch_candles(ticker, interval=interval, period="1mo")
    if df is None or len(df) < 30:
        return "NEUTRAL"
    ema20 = df["Close"].ewm(span=20).mean().iloc[-1]
    ema50 = df["Close"].ewm(span=50).mean().iloc[-1]
    last_close = df["Close"].iloc[-1]
    if last_close > ema20 and ema20 > ema50:
        return "BULLISH"
    if last_close < ema20 and ema20 < ema50:
        return "BEARISH"
    return "NEUTRAL"

def detect_a_plus_setup(df, htf_bias, ticker="", is_nse=False):
    """
    Checks the most recently CLOSED candle for:
    Sweep (last 6 bars vs prior 18-bar structure) -> BOS -> FVG + OB aligned with HTF bias.
    """
    if df is None or len(df) < 40:
        return None

    data = df.iloc[:-1].copy()  # Drop live forming candle
    if data.index.tz is not None:
        data.index = data.index.tz_convert(IST)

    last = data.iloc[-1]        # BOS displacement candle
    prev2 = data.iloc[-3]

    # Separate prior structure window and sweep window (no overlap)
    swing_window = data.iloc[-25:-7]
    sweep_window = data.iloc[-7:-1]
    swing_high = swing_window["High"].max()
    swing_low = swing_window["Low"].min()
    recent_high = sweep_window["High"].max()
    recent_low = sweep_window["Low"].min()

    # Volume & VWAP filters for Indian Stocks
    vwap = None
    if is_nse:
        avg_vol = data["Volume"].iloc[-21:-1].mean()
        if avg_vol <= 0 or last["Volume"] < (avg_vol * VOL_SURGE_MULTIPLIER):
            return None
        today_date = data.index[-1].date()
        today_df = data[data.index.date == today_date]
        if len(today_df) < 4:
            return None
        tp = (today_df["High"] + today_df["Low"] + today_df["Close"]) / 3
        cum_vol = today_df["Volume"].cumsum().iloc[-1]
        if cum_vol <= 0:
            return None
        vwap = (tp * today_df["Volume"]).cumsum().iloc[-1] / cum_vol

    # --- BULLISH A+ SETUP ---
    if htf_bias == "BULLISH":
        if is_nse and last["Close"] < vwap:
            return None
        if recent_low < swing_low and last["Close"] > swing_high and last["Low"] > prev2["High"]:
            ob_candidates = data.iloc[-8:-1]
            bear_candles = ob_candidates[ob_candidates["Close"] < ob_candidates["Open"]]
            ob_low = bear_candles.iloc[-1]["Low"] if not bear_candles.empty else prev2["Low"]
            ob_high = bear_candles.iloc[-1]["High"] if not bear_candles.empty else prev2["High"]
            return {
                "direction": "BULLISH",
                "price": fmt_price(last["Close"], ticker),
                "ob_zone": f"{fmt_price(ob_low, ticker)} – {fmt_price(ob_high, ticker)}",
                "fvg_zone": f"{fmt_price(prev2['High'], ticker)} – {fmt_price(last['Low'], ticker)}",
            }

    # --- BEARISH A+ SETUP ---
    if htf_bias == "BEARISH":
        if is_nse and last["Close"] > vwap:
            return None
        if recent_high > swing_high and last["Close"] < swing_low and last["High"] < prev2["Low"]:
            ob_candidates = data.iloc[-8:-1]
            bull_candles = ob_candidates[ob_candidates["Close"] > ob_candidates["Open"]]
            ob_low = bull_candles.iloc[-1]["Low"] if not bull_candles.empty else prev2["Low"]
            ob_high = bull_candles.iloc[-1]["High"] if not bull_candles.empty else prev2["High"]
            return {
                "direction": "BEARISH",
                "price": fmt_price(last["Close"], ticker),
                "ob_zone": f"{fmt_price(ob_low, ticker)} – {fmt_price(ob_high, ticker)}",
                "fvg_zone": f"{fmt_price(last['High'], ticker)} – {fmt_price(prev2['Low'], ticker)}",
            }

    return None

# ================= STAGE 1: NSE PRE-MARKET F&O FILTER =================
def build_nse_fno_watchlist(notify=True):
    now_ist = datetime.datetime.now(IST)
    used_fallback = False
    try:
        fno_df = capital_market.fno_equity_list()
        fno_df.columns = fno_df.columns.str.strip()
        sym_col = next((c for c in fno_df.columns if c.lower() == "symbol"), None)
        if not sym_col:
            raise ValueError(f"Symbol column not found in fno_equity_list: {list(fno_df.columns)}")
        fno_symbols = set(fno_df[sym_col].astype(str).str.strip().tolist())

        bhav = None
        for days_back in range(1, 6):
            check_date = (now_ist - datetime.timedelta(days=days_back)).strftime("%d-%m-%Y")
            try:
                tmp = capital_market.bhav_copy_with_delivery(trade_date=check_date)
                if tmp is not None and not tmp.empty:
                    bhav = tmp
                    break
            except Exception:
                continue

        if bhav is None or bhav.empty:
            raise ValueError("Bhavcopy unavailable")

        bhav.columns = bhav.columns.str.strip().str.upper()
        bhav["SYMBOL"] = bhav["SYMBOL"].astype(str).str.strip()
        bhav["SERIES"] = bhav["SERIES"].astype(str).str.strip()
        bhav = bhav[(bhav["SERIES"] == "EQ") & (bhav["SYMBOL"].isin(fno_symbols))]
        bhav["DELIV_PER"] = pd.to_numeric(bhav["DELIV_PER"], errors="coerce")
        bhav["TTL_TRD_QNTY"] = pd.to_numeric(bhav["TTL_TRD_QNTY"], errors="coerce")

        filtered = (
            bhav[bhav["DELIV_PER"] >= DELIVERY_THRESHOLD]
            .sort_values(by="TTL_TRD_QNTY", ascending=False)
            .head(20)
        )
        selected = filtered["SYMBOL"].tolist()
        if not selected:
            selected = FALLBACK_FNO
            used_fallback = True
    except Exception as e:
        print(f"NSE Bhavcopy fallback triggered: {e}")
        selected = FALLBACK_FNO
        used_fallback = True

    with open(WATCHLIST_FILE, "w") as f:
        json.dump(selected, f)

    if notify:
        note = " (Fallback list used — NSE cloud access blocked)" if used_fallback else ""
        msg = (
            f"<b>NSE F&amp;O Institutional Watchlist ({now_ist.strftime('%d %b %Y')})</b>\n"
            f"Filter: F&amp;O Only | Prev Day Delivery ≥ {DELIVERY_THRESHOLD}%{note}\n\n"
            + ", ".join(selected)
            + "\n\n<i>Live 5m A+ Scanner active: 9:30 AM – 11:00 AM IST</i>"
        )
        send_telegram(msg)
    return selected

def load_or_build_watchlist():
    if os.path.exists(WATCHLIST_FILE):
        with open(WATCHLIST_FILE, "r") as f:
            return json.load(f)
    return build_nse_fno_watchlist(notify=False)

# ================= STAGE 2: LIVE SCANNERS =================
def scan_nse_stocks():
    stocks = load_or_build_watchlist()
    nifty_bias = get_htf_bias("^NSEI", interval="15m")
    hits = 0

    for sym in stocks:
        ticker = f"{sym}.NS"
        htf_bias = get_htf_bias(ticker, interval="1h")
        if htf_bias == "NEUTRAL":
            continue
        if nifty_bias != "NEUTRAL" and htf_bias != nifty_bias:
            continue

        df_5m = fetch_candles(ticker, interval="5m", period="5d")
        setup = detect_a_plus_setup(df_5m, htf_bias, ticker=ticker, is_nse=True)
        if setup:
            hits += 1
            emoji = "🟢" if setup["direction"] == "BULLISH" else "🔴"
            safe_sym = sym.replace("&", "&amp;")
            msg = (
                f"{emoji} <b>NSE F&amp;O A+ {setup['direction']} | {safe_sym} (5m)</b>\n"
                f"• <b>1H Bias:</b> {htf_bias} (Nifty: {nifty_bias})\n"
                f"• <b>Confluence:</b> Sweep + BOS + {VOL_SURGE_MULTIPLIER}× Vol + VWAP\n"
                f"• <b>Price:</b> ₹{setup['price']}\n"
                f"• <b>OB Zone:</b> <code>{setup['ob_zone']}</code>\n"
                f"• <b>FVG Zone:</b> <code>{setup['fvg_zone']}</code>"
            )
            send_telegram(msg)
    print(f"NSE scan complete. Alerts sent: {hits}")

def scan_forex():
    hits = 0
    for name, ticker in FOREX_INSTRUMENTS.items():
        bias_1h = get_htf_bias(ticker, interval="1h")
        if bias_1h == "NEUTRAL":
            continue
        df_15m = fetch_candles(ticker, interval="15m", period="5d")
        setup = detect_a_plus_setup(df_15m, bias_1h, ticker=ticker, is_nse=False)
        if setup:
            hits += 1
            emoji = "🟢" if setup["direction"] == "BULLISH" else "🔴"
            msg = (
                f"{emoji} <b>FOREX A+ {setup['direction']} | {name} (15m)</b>\n"
                f"• <b>1H Bias:</b> {bias_1h}\n"
                f"• <b>Trigger:</b> Liquidity Sweep → BOS → OB + FVG\n"
                f"• <b>Price:</b> {setup['price']}\n"
                f"• <b>OB Zone:</b> <code>{setup['ob_zone']}</code>\n"
                f"• <b>FVG Zone:</b> <code>{setup['fvg_zone']}</code>"
            )
            send_telegram(msg)
    print(f"Forex scan complete. Alerts sent: {hits}")

# ================= MAIN ROUTER =================
if __name__ == "__main__":
    now_ist = datetime.datetime.now(IST)
    weekday = now_ist.weekday()  # 0=Mon ... 4=Fri
    t = now_ist.time()

    if EVENT_NAME == "workflow_dispatch":
        status = "Markets closed (weekend)" if weekday > 4 else "Scanning live feeds now"
        send_telegram(
            f"✅ <b>SMC Cloud Scanner Connected!</b>\n"
            f"Time: {now_ist.strftime('%d %b %Y, %I:%M %p IST')}\n"
            f"Status: {status}"
        )
        if weekday > 4:
            exit(0)
        scan_forex()
        if datetime.time(9, 30) <= t <= datetime.time(11, 0):
            scan_nse_stocks()
        exit(0)

    if weekday > 4:
        print("Weekend — markets closed.")
        exit(0)

    # Route cleanly by the exact cron schedule that fired
    if EVENT_SCHEDULE == "30 3 * * 1-5":
        build_nse_fno_watchlist(notify=True)
    elif EVENT_SCHEDULE == "*/5 4-5 * * 1-5":
        if datetime.time(9, 30) <= t <= datetime.time(11, 0):
            scan_nse_stocks()
    elif EVENT_SCHEDULE == "*/15 * * * 1-5":
        scan_forex()
    else:
        print(f"Fallback execution at {now_ist}")
        if datetime.time(8, 55) <= t <= datetime.time(9, 10):
            build_nse_fno_watchlist(notify=True)
        if datetime.time(9, 30) <= t <= datetime.time(11, 0):
            scan_nse_stocks()
        scan_forex()
