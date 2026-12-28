from __future__ import annotations

import html
import json
import os
import time
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------- CONFIG ----------------
NY_TZ = ZoneInfo("America/New_York")
IST_TZ = ZoneInfo("Asia/Kolkata")
STATE_FILE = Path("state/alert_state.json")
MAX_SENT_IDS = 1200

SCAN_TIMEFRAMES = [("5m", 5), ("15m", 15)]
LOOKBACK_ALERT_BARS = 4  # Protects against delayed GitHub Actions runs
MAX_REPLAY_BARS = 380

# Exact SMC A+ Full v7 parameters
DS_LEN = 4
SWING_LEN = 6
INT_LEN = 3
DISP_ATR_MULT = 0.8
FVG_MIN_ATR = 0.08
MAX_SWEEP_BARS = 22
DR_LOOKBACK = 40
MIN_RR = 1.5
MAX_OB_AGE_BARS = 120
MAX_OBS_PER_SIDE = 2
MIN_ALERT_SCORE = 6  # Fires 6+, 8+, and 10 tiers

# Watchlist: Display Name -> Yahoo Finance Ticker
# Modify/trim Forex pairs below if you want a shorter list.
SYMBOLS: dict[str, str] = {
    # Gold, Indices & Crypto
    "XAUUSD": "GC=F",
    "SP500": "ES=F",
    "US30": "YM=F",
    "BTCUSD": "BTC-USD",
    # Forex Majors (7)
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDJPY": "USDJPY=X",
    "USDCHF": "USDCHF=X",
    "AUDUSD": "AUDUSD=X",
    "USDCAD": "USDCAD=X",
    "NZDUSD": "NZDUSD=X",
    # Forex Crosses (16)
    "EURGBP": "EURGBP=X",
    "EURJPY": "EURJPY=X",
    "EURCHF": "EURCHF=X",
    "EURAUD": "EURAUD=X",
    "EURCAD": "EURCAD=X",
    "EURNZD": "EURNZD=X",
    "GBPJPY": "GBPJPY=X",
    "GBPCHF": "GBPCHF=X",
    "GBPAUD": "GBPAUD=X",
    "GBPCAD": "GBPCAD=X",
    "GBPNZD": "GBPNZD=X",
    "AUDJPY": "AUDJPY=X",
    "AUDCAD": "AUDCAD=X",
    "CADJPY": "CADJPY=X",
    "CHFJPY": "CHFJPY=X",
    "NZDJPY": "NZDJPY=X",
}


def symbol_buffers(sym: str) -> tuple[float, float, int]:
    """Returns (spread_buffer, sl_buffer, price_decimals)."""
    if sym == "BTCUSD":
        return 15.0, 25.0, 2
    if sym == "US30":
        return 3.0, 5.0, 2
    if sym == "SP500":
        return 0.5, 1.0, 2
    if sym == "XAUUSD":
        return 0.30, 0.50, 2
    if "JPY" in sym:
        return 0.008, 0.005, 3
    return 0.00008, 0.00005, 5


def is_weekend_crypto_only(now_utc: datetime) -> bool:
    """Sat full day & Sun before 22:00 UTC -> scan BTCUSD only."""
    wd = now_utc.weekday()
    return wd == 5 or (wd == 6 and now_utc.hour < 22)


# ---------------- TELEGRAM & STATE ----------------
def load_state() -> set[str]:
    if not STATE_FILE.exists():
        return set()
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return set(data.get("sent_ids", []))
    except Exception:
        return set()


def save_state(sent_ids: list[str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    # Preserve insertion order, cap size
    trimmed = sent_ids[-MAX_SENT_IDS:]
    STATE_FILE.write_text(json.dumps({"sent_ids": trimmed}, indent=2), encoding="utf-8")


def send_telegram(token: str, chat_id: str, text_html: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text_html,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    for attempt in range(2):
        try:
            r = requests.post(url, json=payload, timeout=20)
            if r.status_code == 200:
                return True
            print(f"[Telegram] HTTP {r.status_code}: {r.text[:200]}")
        except Exception as exc:
            print(f"[Telegram] Error (attempt {attempt + 1}): {exc}")
        time.sleep(2)
    return False


# ---------------- DATA FETCHING ----------------
def normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    cols = {c: str(c).strip() for c in df.columns}
    df = df.rename(columns=cols)
    needed = ["Open", "High", "Low", "Close"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    out = df[needed].copy()
    out = out.apply(pd.to_numeric, errors="coerce").dropna()
    if out.empty:
        return pd.DataFrame()
    idx = pd.to_datetime(out.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    out.index = idx
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def fetch_batch(tickers: list[str], period: str, interval: str) -> dict[str, pd.DataFrame]:
    result: dict[str, pd.DataFrame] = {}
    single = len(tickers) == 1
    raw = pd.DataFrame()
    for attempt in range(2):
        try:
            raw = yf.download(
                tickers=tickers if not single else tickers[0],
                period=period,
                interval=interval,
                group_by="ticker" if not single else "column",
                auto_adjust=True,
                multi_level_index=not single,
                threads=True,
                progress=False,
            )
            if raw is not None and not raw.empty:
                break
        except Exception as exc:
            print(f"[yfinance] {interval} attempt {attempt + 1} failed: {exc}")
        time.sleep(3)

    if raw is None or raw.empty:
        return result

    if single:
        result[tickers[0]] = normalize_df(raw)
        return result

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        for tk in tickers:
            sub = None
            if tk in lvl0:
                sub = raw[tk]
            elif tk in lvl1:
                sub = raw.xs(tk, level=1, axis=1)
            if sub is not None:
                norm = normalize_df(sub)
                if not norm.empty:
                    result[tk] = norm
    return result


def drop_incomplete_tail(df: pd.DataFrame, interval_min: int, now_utc: datetime) -> pd.DataFrame:
    if df.empty:
        return df
    last_open = df.index[-1]
    if interval_min >= 1440:
        if last_open.date() >= now_utc.date():
            return df.iloc[:-1]
        return df
    if last_open + timedelta(minutes=interval_min) > now_utc:
        return df.iloc[:-1]
    return df


def resample_4h(df_1h: pd.DataFrame, now_utc: datetime) -> pd.DataFrame:
    if df_1h.empty:
        return pd.DataFrame()
    df_4h = (
        df_1h.resample("4h", origin="epoch")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        .dropna()
    )
    return drop_incomplete_tail(df_4h, 240, now_utc)


# ---------------- SMC ENGINE ----------------
def compute_atr14(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray) -> np.ndarray:
    n = len(closes)
    tr = np.zeros(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(
            highs[i] - lows[i],
            abs(highs[i] - closes[i - 1]),
            abs(lows[i] - closes[i - 1]),
        )
    atr = pd.Series(tr).ewm(alpha=1.0 / 14.0, adjust=False).mean().to_numpy()
    return atr


def compute_htf_bias_timeline(df: pd.DataFrame, interval_min: int, ds_len: int = DS_LEN) -> tuple[list[int], list[int]]:
    """Returns (bar_close_epoch_sec, bias_dir) matching v7 f_htf() without lookahead."""
    if df.empty or len(df) < 2 * ds_len + 2:
        return [], []
    h = df["High"].to_numpy(dtype=float)
    l = df["Low"].to_numpy(dtype=float)
    c = df["Close"].to_numpy(dtype=float)
    n = len(c)
    close_secs: list[int] = []
    biases: list[int] = []
    last_ph = np.nan
    last_pl = np.nan
    bias = 0
    for i in range(n):
        if i >= 2 * ds_len:
            p = i - ds_len
            pv_h = h[p]
            pv_l = l[p]
            is_ph = all(h[j] < pv_h for j in range(p - ds_len, p)) and all(h[j] <= pv_h for j in range(p + 1, i + 1))
            is_pl = all(l[j] > pv_l for j in range(p - ds_len, p)) and all(l[j] >= pv_l for j in range(p + 1, i + 1))
            if is_ph:
                last_ph = pv_h
            if is_pl:
                last_pl = pv_l
        if not np.isnan(last_ph) and c[i] > last_ph:
            bias = 1
        elif not np.isnan(last_pl) and c[i] < last_pl:
            bias = -1
        bar_close = df.index[i] + timedelta(minutes=interval_min)
        close_secs.append(int(bar_close.timestamp()))
        biases.append(bias)
    return close_secs, biases


def compute_dr_eq_timeline(df_1h: pd.DataFrame, lookback: int = DR_LOOKBACK) -> tuple[list[int], list[float]]:
    if df_1h.empty or len(df_1h) < lookback:
        return [], []
    hi = df_1h["High"].rolling(lookback).max()
    lo = df_1h["Low"].rolling(lookback).min()
    eq = (hi + lo) * 0.5
    close_secs: list[int] = []
    vals: list[float] = []
    for ts, val in eq.items():
        if pd.notna(val):
            close_secs.append(int((ts + timedelta(hours=1)).timestamp()))
            vals.append(float(val))
    return close_secs, vals


def lookup_latest(close_secs: list[int], vals: list, target_sec: int, default=0):
    if not close_secs:
        return default
    idx = bisect_left(close_secs, target_sec + 1) - 1
    if idx < 0:
        return default
    return vals[idx]


@dataclass
class ObZone:
    top: float
    bot: float
    eq: float
    sweep_ext: float
    tp_price: float
    dir: int
    score: int
    created_idx: int
    origin_ts: pd.Timestamp
    tapped: bool
    confirmed: bool
    sweep_src: str
    rr: float
    entry: float
    base_flags: dict[str, bool]


def calc_target(active_obs: list[ObZone], direction: int, entry: float, risk: float, pd_lvl: float | None, pw_lvl: float | None, atr_v: float) -> float:
    best = None
    min_d = max(risk * 0.5, atr_v * 0.5)
    for z in active_obs:
        if direction == 1 and z.dir == -1 and z.bot > entry + min_d:
            best = z.bot if best is None else min(best, z.bot)
        elif direction == -1 and z.dir == 1 and z.top < entry - min_d:
            best = z.top if best is None else max(best, z.top)
    if best is None:
        if pd_lvl is not None and ((direction == 1 and pd_lvl > entry + min_d) or (direction == -1 and pd_lvl < entry - min_d)):
            best = pd_lvl
        elif pw_lvl is not None and ((direction == 1 and pw_lvl > entry + min_d) or (direction == -1 and pw_lvl < entry - min_d)):
            best = pw_lvl
    if best is None:
        return entry + direction * atr_v * 4.5
    return best


def prune_obs(active_obs: list[ObZone], side: int, max_keep: int = MAX_OBS_PER_SIDE) -> None:
    while sum(1 for z in active_obs if z.dir == side) >= max_keep:
        for idx, z in enumerate(active_obs):
            if z.dir == side:
                active_obs.pop(idx)
                break


def scan_symbol_timeframe(
    sym: str,
    tf_label: str,
    tf_min: int,
    df_ltf: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    df_1d: pd.DataFrame,
) -> list[dict]:
    if len(df_ltf) < 80 or len(df_1h) < 45 or len(df_4h) < 15 or len(df_1d) < 15:
        return []

    df = df_ltf.iloc[-MAX_REPLAY_BARS:].copy()
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    times = df.index
    n = len(df)
    atr = compute_atr14(highs, lows, closes)
    spread_buf, sl_buf, decimals = symbol_buffers(sym)

    # HTF bias + DR EQ timelines (strictly closed bars only)
    t1d, b1d = compute_htf_bias_timeline(df_1d, 1440)
    t4h, b4h = compute_htf_bias_timeline(df_4h, 240)
    t1h, b1h = compute_htf_bias_timeline(df_1h, 60)
    t_eq, v_eq = compute_dr_eq_timeline(df_1h, DR_LOOKBACK)

    # Daily & Weekly H/L lookup tables (strictly completed prior day/week)
    daily_dates = [ts.date() for ts in df_1d.index]
    daily_hi = df_1d["High"].to_numpy(dtype=float)
    daily_lo = df_1d["Low"].to_numpy(dtype=float)

    week_agg: dict[tuple[int, int], list[float]] = {}
    for ts, row in df_1d.iterrows():
        wk = ts.isocalendar()[:2]
        if wk not in week_agg:
            week_agg[wk] = [float(row["High"]), float(row["Low"])]
        else:
            week_agg[wk][0] = max(week_agg[wk][0], float(row["High"]))
            week_agg[wk][1] = min(week_agg[wk][1], float(row["Low"]))
    week_keys = sorted(week_agg.keys())

    # State variables matching v7
    sw_h = sw_l = None
    sw_h_brk = sw_h_sw = False
    sw_l_brk = sw_l_sw = False
    i_h = i_l = None
    i_h_sw = i_l_sw = False
    st_tr = 0

    s_bar = b_bar = None
    s_low = b_hi = 0.0
    s_dw = s_ses = False
    b_dw = b_ses = False
    s_src = b_src = ""
    b_fvg = r_fvg = None

    in_asian_prev = False
    in_lon_prev = False
    a_cur_h = a_cur_l = asia_h = asia_l = None
    l_cur_h = l_cur_l = lon_h = lon_l = None
    as_h_sw = as_l_sw = ln_h_sw = ln_l_sw = False
    prev_pdh = prev_pdl = prev_pwh = prev_pwl = None
    pdh_sw = pdl_sw = pwh_sw = pwl_sw = False

    active_obs: list[ObZone] = []
    events: list[dict] = []
    alert_from_idx = max(0, n - LOOKBACK_ALERT_BARS)

    for i in range(n):
        ts_open = times[i]
        ts_close_sec = int((ts_open + timedelta(minutes=tf_min)).timestamp())
        op, hi, lo, cl = opens[i], highs[i], lows[i], closes[i]
        atr_v = float(atr[i])
        atr_ok = not np.isnan(atr_v) and atr_v > 0

        # Sessions (America/New_York, DST-safe)
        ny_dt = ts_open.astimezone(NY_TZ)
        hm = ny_dt.hour * 100 + ny_dt.minute
        in_asian = 2000 <= hm < 2400
        in_lon = 200 <= hm < 500
        in_ny = 700 <= hm < 1000
        in_kz = in_lon or in_ny

        if in_asian and not in_asian_prev:
            a_cur_h, a_cur_l = hi, lo
        elif in_asian:
            a_cur_h = hi if a_cur_h is None else max(a_cur_h, hi)
            a_cur_l = lo if a_cur_l is None else min(a_cur_l, lo)
        if not in_asian and in_asian_prev:
            asia_h, asia_l = a_cur_h, a_cur_l
            as_h_sw = as_l_sw = False

        if in_lon and not in_lon_prev:
            l_cur_h, l_cur_l = hi, lo
        elif in_lon:
            l_cur_h = hi if l_cur_h is None else max(l_cur_h, hi)
            l_cur_l = lo if l_cur_l is None else min(l_cur_l, lo)
        if not in_lon and in_lon_prev:
            lon_h, lon_l = l_cur_h, l_cur_l
            ln_h_sw = ln_l_sw = False

        in_asian_prev = in_asian
        in_lon_prev = in_lon

        # Prior Day / Week levels
        d_idx = bisect_left(daily_dates, ts_open.date()) - 1
        pdh = float(daily_hi[d_idx]) if d_idx >= 0 else None
        pdl = float(daily_lo[d_idx]) if d_idx >= 0 else None
        if pdh != prev_pdh:
            pdh_sw = False
            prev_pdh = pdh
        if pdl != prev_pdl:
            pdl_sw = False
            prev_pdl = pdl

        wk_key = ts_open.date().isocalendar()[:2]
        w_idx = bisect_left(week_keys, wk_key) - 1
        pwh = week_agg[week_keys[w_idx]][0] if w_idx >= 0 else None
        pwl = week_agg[week_keys[w_idx]][1] if w_idx >= 0 else None
        if pwh != prev_pwh:
            pwh_sw = False
            prev_pwh = pwh
        if pwl != prev_pwl:
            pwl_sw = False
            prev_pwl = pwl

        # 1) Manage existing active OBs (Tap + Rejection -> +2 upgrade!)
        for idx in range(len(active_obs) - 1, -1, -1):
            z = active_obs[idx]
            if i > z.created_idx:
                tap = (z.dir == 1 and lo <= z.top and hi >= z.bot) or (
                    z.dir == -1 and hi >= z.bot and lo <= z.top
                )
                if tap:
                    z.tapped = True
                    rj = (
                        z.dir == 1 and cl > op and (cl >= z.eq or cl > highs[i - 1])
                    ) or (
                        z.dir == -1 and cl < op and (cl <= z.eq or cl < lows[i - 1])
                    )
                    if not z.confirmed and rj:
                        z.confirmed = True
                        z.score = min(z.score + 2, 10)
                        if z.score >= MIN_ALERT_SCORE and i >= alert_from_idx:
                            events.append({
                                "id": f"{sym}|{tf_label}|{z.dir}|CONF|{z.origin_ts.isoformat()}|{z.score}",
                                "symbol": sym,
                                "tf": tf_label,
                                "dir": "LONG" if z.dir == 1 else "SHORT",
                                "kind": "TAP + REJECTION CONFIRMED",
                                "score": z.score,
                                "entry": z.entry,
                                "top": z.top,
                                "bot": z.bot,
                                "sl": z.sweep_ext,
                                "tp": z.tp_price,
                                "rr": z.rr,
                                "sweep_src": z.sweep_src,
                                "flags": {**z.base_flags, "Tap+Reject": True},
                                "event_ts": ts_open,
                                "decimals": decimals,
                            })

                hit_sl = z.tapped and (
                    (z.dir == 1 and lo <= z.sweep_ext) or (z.dir == -1 and hi >= z.sweep_ext)
                )
                hit_tp = z.tapped and (
                    (z.dir == 1 and hi >= z.tp_price) or (z.dir == -1 and lo <= z.tp_price)
                )
                is_brk = (z.dir == 1 and cl < z.bot) or (z.dir == -1 and cl > z.top)
                is_exp = (i - z.created_idx) > MAX_OB_AGE_BARS
                if hit_sl or hit_tp or is_brk or is_exp:
                    active_obs.pop(idx)

        # 2) Swing & internal pivots
        if i >= 2 * SWING_LEN:
            p = i - SWING_LEN
            pv_h, pv_l = highs[p], lows[p]
            if all(highs[j] < pv_h for j in range(p - SWING_LEN, p)) and all(highs[j] <= pv_h for j in range(p + 1, i + 1)):
                sw_h = pv_h
                sw_h_brk = sw_h_sw = False
            if all(lows[j] > pv_l for j in range(p - SWING_LEN, p)) and all(lows[j] >= pv_l for j in range(p + 1, i + 1)):
                sw_l = pv_l
                sw_l_brk = sw_l_sw = False

        if i >= 2 * INT_LEN:
            p = i - INT_LEN
            pv_h, pv_l = highs[p], lows[p]
            if all(highs[j] < pv_h for j in range(p - INT_LEN, p)) and all(highs[j] <= pv_h for j in range(p + 1, i + 1)):
                i_h = pv_h
                i_h_sw = False
            if all(lows[j] > pv_l for j in range(p - INT_LEN, p)) and all(lows[j] >= pv_l for j in range(p + 1, i + 1)):
                i_l = pv_l
                i_l_sw = False

        # 3) FVG detection
        if atr_ok and i >= 2:
            if lo > highs[i - 2] and (lo - highs[i - 2]) >= FVG_MIN_ATR * atr_v:
                b_fvg = i
            if hi < lows[i - 2] and (lows[i - 2] - hi) >= FVG_MIN_ATR * atr_v:
                r_fvg = i

        if i == 0:
            continue

        # 4) Liquidity sweeps (sell-side for longs)
        g_s = t_dw = t_ss = False
        t_lo = lo
        t_nm = ""
        if pwl is not None and not pwl_sw and ((lo < pwl and cl > pwl) or (lows[i - 1] < pwl and closes[i - 1] <= pwl and cl > pwl)):
            pwl_sw = True
            g_s = t_dw = t_ss = True
            t_nm = "PWL"
            t_lo = min(lo, lows[i - 1])
        if pdl is not None and not pdl_sw and ((lo < pdl and cl > pdl) or (lows[i - 1] < pdl and closes[i - 1] <= pdl and cl > pdl)):
            pdl_sw = True
            g_s = t_dw = t_ss = True
            t_nm = "PDL" if not t_nm else f"{t_nm}+PDL"
            t_lo = min(t_lo, lo, lows[i - 1])
        if asia_l is not None and not in_asian and not as_l_sw and ((lo < asia_l and cl > asia_l) or (lows[i - 1] < asia_l and closes[i - 1] <= asia_l and cl > asia_l)):
            as_l_sw = True
            g_s = t_ss = True
            t_nm = "AsiaL" if not t_nm else f"{t_nm}+AsiaL"
            t_lo = min(t_lo, lo, lows[i - 1])
        if lon_l is not None and not in_lon and not ln_l_sw and ((lo < lon_l and cl > lon_l) or (lows[i - 1] < lon_l and closes[i - 1] <= lon_l and cl > lon_l)):
            ln_l_sw = True
            g_s = t_ss = True
            t_nm = "LonL" if not t_nm else f"{t_nm}+LonL"
            t_lo = min(t_lo, lo, lows[i - 1])
        if sw_l is not None and not sw_l_sw and ((lo < sw_l and cl > sw_l) or (lows[i - 1] < sw_l and closes[i - 1] <= sw_l and cl > sw_l)):
            sw_l_sw = True
            if not g_s:
                g_s = True
                t_nm = "SSL"
                t_lo = min(lo, lows[i - 1])
        if i_l is not None and not i_l_sw and ((lo < i_l and cl > i_l) or (lows[i - 1] < i_l and closes[i - 1] <= i_l and cl > i_l)):
            i_l_sw = True
            if not g_s:
                g_s = True
                t_nm = "IntL"
                t_lo = min(lo, lows[i - 1])
        if g_s:
            s_bar, s_low, s_dw, s_ses, s_src = i, t_lo, t_dw, t_ss, t_nm

        # Buy-side sweeps for shorts
        g_b = u_dw = u_ss = False
        u_hi = hi
        u_nm = ""
        if pwh is not None and not pwh_sw and ((hi > pwh and cl < pwh) or (highs[i - 1] > pwh and closes[i - 1] >= pwh and cl < pwh)):
            pwh_sw = True
            g_b = u_dw = u_ss = True
            u_nm = "PWH"
            u_hi = max(hi, highs[i - 1])
        if pdh is not None and not pdh_sw and ((hi > pdh and cl < pdh) or (highs[i - 1] > pdh and closes[i - 1] >= pdh and cl < pdh)):
            pdh_sw = True
            g_b = u_dw = u_ss = True
            u_nm = "PDH" if not u_nm else f"{u_nm}+PDH"
            u_hi = max(u_hi, hi, highs[i - 1])
        if asia_h is not None and not in_asian and not as_h_sw and ((hi > asia_h and cl < asia_h) or (highs[i - 1] > asia_h and closes[i - 1] >= asia_h and cl < asia_h)):
            as_h_sw = True
            g_b = u_ss = True
            u_nm = "AsiaH" if not u_nm else f"{u_nm}+AsiaH"
            u_hi = max(u_hi, hi, highs[i - 1])
        if lon_h is not None and not in_lon and not ln_h_sw and ((hi > lon_h and cl < lon_h) or (highs[i - 1] > lon_h and closes[i - 1] >= lon_h and cl < lon_h)):
            ln_h_sw = True
            g_b = u_ss = True
            u_nm = "LonH" if not u_nm else f"{u_nm}+LonH"
            u_hi = max(u_hi, hi, highs[i - 1])
        if sw_h is not None and not sw_h_sw and ((hi > sw_h and cl < sw_h) or (highs[i - 1] > sw_h and closes[i - 1] >= sw_h and cl < sw_h)):
            sw_h_sw = True
            if not g_b:
                g_b = True
                u_nm = "BSL"
                u_hi = max(hi, highs[i - 1])
        if i_h is not None and not i_h_sw and ((hi > i_h and cl < i_h) or (highs[i - 1] > i_h and closes[i - 1] >= i_h and cl < i_h)):
            i_h_sw = True
            if not g_b:
                g_b = True
                u_nm = "IntH"
                u_hi = max(hi, highs[i - 1])
        if g_b:
            b_bar, b_hi, b_dw, b_ses, b_src = i, u_hi, u_dw, u_ss, u_nm

        # Lookup HTF state at this bar's close
        bias_1d = lookup_latest(t1d, b1d, ts_close_sec, 0)
        bias_4h = lookup_latest(t4h, b4h, ts_close_sec, 0)
        bias_1h = lookup_latest(t1h, b1h, ts_close_sec, 0)
        dr_eq = lookup_latest(t_eq, v_eq, ts_close_sec, None)
        htf_bull = bias_4h == 1 and bias_1h == 1
        htf_bear = bias_4h == -1 and bias_1h == -1

        # 5) Bullish BOS/CHoCH -> Long OB
        if sw_h is not None and not sw_h_brk and cl > sw_h and closes[i - 1] <= sw_h:
            sw_h_brk = True
            bt = "CHoCH" if st_tr == -1 else "BOS"
            st_tr = 1
            if i >= 2:
                max_body = max(
                    abs(closes[i] - opens[i]),
                    abs(closes[i - 1] - opens[i - 1]),
                    abs(closes[i - 2] - opens[i - 2]),
                )
            else:
                max_body = abs(cl - op)
            ok_s = s_bar is not None and (i - s_bar) <= MAX_SWEEP_BARS
            ok_d = atr_ok and max_body >= DISP_ATR_MULT * atr_v and cl > op
            ok_f = b_fvg is not None and s_bar is not None and b_fvg >= s_bar and (i - b_fvg) <= MAX_SWEEP_BARS

            if ok_s and ok_d and ok_f and s_bar is not None:
                m_lb = min(max(i - s_bar, 0), min(i, 25))
                o_k = i
                found = False
                ref_low = None
                for off in range(m_lb + 1):
                    k = i - off
                    if closes[k] < opens[k] and (not found or lows[k] < ref_low):
                        ref_low = lows[k]
                        o_k = k
                        found = True
                if not found:
                    ref_low = lows[i]
                    for off in range(m_lb + 1):
                        k = i - off
                        if lows[k] < ref_low:
                            ref_low = lows[k]
                            o_k = k

                o_t = max(highs[o_k], lows[o_k] + 10 ** (-decimals))
                o_b = lows[o_k]
                o_e = (o_t + o_b) * 0.5
                sl = min(s_low, o_b) - sl_buf
                en = o_e
                risk = (en - sl) + spread_buf
                tp = calc_target(active_obs, 1, en, risk, pdh, pwh, atr_v)
                rr = ((tp - en) - spread_buf) / risk if risk > 0 else 0.0

                f_htf = htf_bull
                f_dw = (bias_1d == 1) or s_dw
                f_disc = dr_eq is not None and o_e < dr_eq
                f_kz = in_kz or s_ses
                sc = (2 if f_htf else 0) + (2 if f_dw else 0) + (2 if f_disc else 0) + (2 if f_kz else 0)

                if rr >= MIN_RR and sc >= 4:  # Track 4/10 so tap+reject can upgrade to 6/10
                    prune_obs(active_obs, 1)
                    flags = {"HTF 4H+1H": f_htf, "1D/PDL/PWL": f_dw, "Discount": f_disc, "KZ/Session": f_kz}
                    z = ObZone(
                        top=o_t, bot=o_b, eq=o_e, sweep_ext=sl, tp_price=tp,
                        dir=1, score=sc, created_idx=i, origin_ts=times[o_k],
                        tapped=False, confirmed=False, sweep_src=f"{s_src}+{bt}",
                        rr=rr, entry=en, base_flags=flags,
                    )
                    active_obs.append(z)
                    s_bar = None
                    if sc >= MIN_ALERT_SCORE and i >= alert_from_idx:
                        events.append({
                            "id": f"{sym}|{tf_label}|1|READY|{times[o_k].isoformat()}|{sc}",
                            "symbol": sym,
                            "tf": tf_label,
                            "dir": "LONG",
                            "kind": "NEW UNMITIGATED OB (READY)",
                            "score": sc,
                            "entry": en,
                            "top": o_t,
                            "bot": o_b,
                            "sl": sl,
                            "tp": tp,
                            "rr": rr,
                            "sweep_src": z.sweep_src,
                            "flags": {**flags, "Tap+Reject": False},
                            "event_ts": ts_open,
                            "decimals": decimals,
                        })

        # 6) Bearish BOS/CHoCH -> Short OB
        if sw_l is not None and not sw_l_brk and cl < sw_l and closes[i - 1] >= sw_l:
            sw_l_brk = True
            bt = "CHoCH" if st_tr == 1 else "BOS"
            st_tr = -1
            if i >= 2:
                max_body = max(
                    abs(closes[i] - opens[i]),
                    abs(closes[i - 1] - opens[i - 1]),
                    abs(closes[i - 2] - opens[i - 2]),
                )
            else:
                max_body = abs(cl - op)
            ok_s = b_bar is not None and (i - b_bar) <= MAX_SWEEP_BARS
            ok_d = atr_ok and max_body >= DISP_ATR_MULT * atr_v and cl < op
            ok_f = r_fvg is not None and b_bar is not None and r_fvg >= b_bar and (i - r_fvg) <= MAX_SWEEP_BARS

            if ok_s and ok_d and ok_f and b_bar is not None:
                m_lb = min(max(i - b_bar, 0), min(i, 25))
                o_k = i
                found = False
                ref_hi = None
                for off in range(m_lb + 1):
                    k = i - off
                    if closes[k] > opens[k] and (not found or highs[k] > ref_hi):
                        ref_hi = highs[k]
                        o_k = k
                        found = True
                if not found:
                    ref_hi = highs[i]
                    for off in range(m_lb + 1):
                        k = i - off
                        if highs[k] > ref_hi:
                            ref_hi = highs[k]
                            o_k = k

                o_t = max(highs[o_k], lows[o_k] + 10 ** (-decimals))
                o_b = lows[o_k]
                o_e = (o_t + o_b) * 0.5
                sl = max(b_hi, o_t) + sl_buf
                en = o_e
                risk = (sl - en) + spread_buf
                tp = calc_target(active_obs, -1, en, risk, pdl, pwl, atr_v)
                rr = ((en - tp) - spread_buf) / risk if risk > 0 else 0.0

                f_htf = htf_bear
                f_dw = (bias_1d == -1) or b_dw
                f_prem = dr_eq is not None and o_e > dr_eq
                f_kz = in_kz or b_ses
                sc = (2 if f_htf else 0) + (2 if f_dw else 0) + (2 if f_prem else 0) + (2 if f_kz else 0)

                if rr >= MIN_RR and sc >= 4:
                    prune_obs(active_obs, -1)
                    flags = {"HTF 4H+1H": f_htf, "1D/PDH/PWH": f_dw, "Premium": f_prem, "KZ/Session": f_kz}
                    z = ObZone(
                        top=o_t, bot=o_b, eq=o_e, sweep_ext=sl, tp_price=tp,
                        dir=-1, score=sc, created_idx=i, origin_ts=times[o_k],
                        tapped=False, confirmed=False, sweep_src=f"{b_src}+{bt}",
                        rr=rr, entry=en, base_flags=flags,
                    )
                    active_obs.append(z)
                    b_bar = None
                    if sc >= MIN_ALERT_SCORE and i >= alert_from_idx:
                        events.append({
                            "id": f"{sym}|{tf_label}|-1|READY|{times[o_k].isoformat()}|{sc}",
                            "symbol": sym,
                            "tf": tf_label,
                            "dir": "SHORT",
                            "kind": "NEW UNMITIGATED OB (READY)",
                            "score": sc,
                            "entry": en,
                            "top": o_t,
                            "bot": o_b,
                            "sl": sl,
                            "tp": tp,
                            "rr": rr,
                            "sweep_src": z.sweep_src,
                            "flags": {**flags, "Tap+Reject": False},
                            "event_ts": ts_open,
                            "decimals": decimals,
                        })

    return events


def format_alert(ev: dict) -> str:
    score = ev["score"]
    if score >= 10:
        tier = "10/10 MAX CONFIRMED"
        badge = "🔥🔥🔥"
    elif score >= 8:
        tier = f"{score}/10 (8+ HIGH CONVICTION)"
        badge = "🔥🔥"
    else:
        tier = f"{score}/10 (6+ A+ SETUP)"
        badge = "🔥"

    dec = ev["decimals"]
    f = lambda v: f"{v:.{dec}f}"
    ist_str = ev["event_ts"].astimezone(IST_TZ).strftime("%d %b %H:%M IST")
    checks = " | ".join(f"{'✅' if ok else '▫️'}{html.escape(k)}" for k, ok in ev["flags"].items())
    tip = (
        "Zone already tapped & rejected — verify LTF structure before entry."
        if ev["flags"].get("Tap+Reject")
        else "Wait for price tap + 1m CHoCH / 5m rejection wick (avoid blind limit)."
    )

    return (
        f"{badge} <b>{tier}</b>\n"
        f"<b>{html.escape(ev['symbol'])} {html.escape(ev['tf'])} — {ev['dir']}</b>\n"
        f"<i>{html.escape(ev['kind'])}</i>\n\n"
        f"<b>Zone:</b> <code>{f(ev['bot'])} – {f(ev['top'])}</code>\n"
        f"<b>50% EQ Entry:</b> <code>{f(ev['entry'])}</code>\n"
        f"<b>SL:</b> <code>{f(ev['sl'])}</code>  |  <b>TP:</b> <code>{f(ev['tp'])}</code> ({ev['rr']:.1f}R)\n"
        f"<b>Trigger:</b> {html.escape(ev['sweep_src'])}\n"
        f"<b>Checks:</b> {checks}\n"
        f"<b>Bar Time:</b> {ist_str}\n\n"
        f"<i>Note: {tip}</i>"
    )


def main() -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    send_test = os.environ.get("SEND_TEST", "false").lower() == "true"

    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.")

    now_utc = datetime.now(timezone.utc)
    if is_weekend_crypto_only(now_utc):
        active_symbols = {"BTCUSD": SYMBOLS["BTCUSD"]}
        mode_note = "Weekend (BTCUSD only)"
    else:
        active_symbols = SYMBOLS
        mode_note = "Weekday (Full 27 symbols)"

    if send_test:
        ok = send_telegram(
            token,
            chat_id,
            f"✅ <b>SMC A+ v7 Alerts Connected</b>\n"
            f"Mode: {mode_note}\n"
            f"Timeframes: 5m &amp; 15m | Tiers: <b>6+</b>, <b>8+</b>, <b>10</b>\n"
            f"Includes: FX (23) + XAUUSD + SP500 + US30 + BTCUSD",
        )
        print(f"[Test] Telegram send ok={ok}")

    tickers = list(active_symbols.values())
    print(f"[Run] {now_utc.strftime('%Y-%m-%d %H:%M UTC')} | {mode_note}")

    data_1d = fetch_batch(tickers, period="180d", interval="1d")
    data_1h = fetch_batch(tickers, period="60d", interval="1h")
    data_15m = fetch_batch(tickers, period="15d", interval="15m")
    data_5m = fetch_batch(tickers, period="10d", interval="5m")

    sent_set = load_state()
    sent_order = list(sent_set)
    found = 0
    sent = 0
    dupes = 0

    for sym, tk in active_symbols.items():
        df_1d = drop_incomplete_tail(data_1d.get(tk, pd.DataFrame()), 1440, now_utc)
        df_1h = drop_incomplete_tail(data_1h.get(tk, pd.DataFrame()), 60, now_utc)
        df_4h = resample_4h(df_1h, now_utc)
        if df_1d.empty or df_1h.empty or df_4h.empty:
            print(f"[Skip] {sym} ({tk}): missing HTF data")
            continue

        for tf_label, tf_min in SCAN_TIMEFRAMES:
            raw_ltf = data_5m.get(tk, pd.DataFrame()) if tf_min == 5 else data_15m.get(tk, pd.DataFrame())
            df_ltf = drop_incomplete_tail(raw_ltf, tf_min, now_utc)
            if df_ltf.empty:
                continue

            evs = scan_symbol_timeframe(sym, tf_label, tf_min, df_ltf, df_1h, df_4h, df_1d)
            for ev in evs:
                found += 1
                eid = ev["id"]
                if eid in sent_set:
                    dupes += 1
                    continue
                msg = format_alert(ev)
                if send_telegram(token, chat_id, msg):
                    sent_set.add(eid)
                    sent_order.append(eid)
                    sent += 1
                    print(f"[Sent] {ev['symbol']} {ev['tf']} {ev['dir']} {ev['score']}/10 ({ev['kind']})")
                    time.sleep(0.5)

    save_state(sent_order)
    print(f"[Done] Scanned {len(active_symbols)} symbols | Found: {found} | Sent: {sent} | Skipped dupes: {dupes}")


if __name__ == "__main__":
    main()
