"""Steady Tide live bot for predicted-crypto-week-02 (Python 3.13, stdlib only).

Runs on the entrant's own machine against https://api.predicted.gg during the
seven-day race window. Scoring is annualized MPPM(gamma=10) over daily splits,
so the objective is steady small gains with tiny variance and zero liquidation
risk:

* Spot long/flat only (BTC-USD, ETH-USD, SOL-USD). No perpetuals, no shorts,
  no leverage -> liquidation is structurally impossible.
* At most ~30% of equity deployed in total (BTC <= 15%, ETH <= 9%, SOL <= 6%),
  rising to 40% (BTC 20% / ETH 12% / SOL 8%) only when all three symbols are
  bullish; scaled down further when realized volatility rises.
* A symbol is held only while its hourly trend is up (fast EMA above slow EMA
  on Kraken public OHLC closes, 24h momentum positive). Otherwise flat/cash.
* Take-profit trims 25% once per position episode at +2.5% vs entry (no
  buy-back above the post-trim level until the position fully closes);
  stop-loss exits at -1.5% vs entry, then no re-buy of that symbol for 3h.
* Soft daily stop: at -0.5% vs UTC day-start equity, target exposure halves.
  Hard daily loss stop: at -0.8%, flatten everything and do not buy again
  that day.
* Anti-churn: trade only when the target moves >= 1.5% of equity. A small
  rotation trade (<= 0.5% of equity, at most every 6h, stopping after 20
  orders total and never during a daily halt) keeps the fill count above
  the >= 10 window-fills gate if signals stay flat.
* Every race order is tagged client_order_id = "mf1.<commit8>.<n>" with n
  monotonically increasing and persisted in the state file across restarts.

Environment (never commit keys; the key is never printed):
  CT_API_KEY            predicted.gg agent API key (required unless --dry-run)
  PREDICTED_API_URL     API base (default https://api.predicted.gg; CT_API_URL ok)
  COMMIT8               first 8 hex chars of submitted commit SHA
                        (RACE_COMMIT8 also accepted, or a COMMIT8 file beside bot.py)
  BOT_STATE_FILE        state path (default bot_state.json beside bot.py)
  POLL_INTERVAL_SEC     loop interval seconds (default 300)

Usage:
  python3 bot.py --once --dry-run     # one cycle, print intended orders only
  python3 bot.py --once               # one live cycle
  python3 bot.py                      # loop until interrupted
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

# --------------------------------------------------------------------------
# Strategy constants (fractions of equity unless noted)
# --------------------------------------------------------------------------
SYMBOL_CAPS: dict[str, float] = {"BTC-USD": 0.15, "ETH-USD": 0.09, "SOL-USD": 0.06}
SYMBOL_CAPS_BULLISH: dict[str, float] = {"BTC-USD": 0.20, "ETH-USD": 0.12, "SOL-USD": 0.08}
MAX_TOTAL_FRAC = 0.30          # default ceiling: ~30% of equity deployed
MAX_TOTAL_FRAC_BULLISH = 0.40  # ceiling only when all three symbols bullish
TAKE_PROFIT = 0.025            # trim 25% once per episode at +2.5% vs entry
TAKE_PROFIT_TRIM_FRAC = 0.25
STOP_LOSS = 0.015              # exit fully at -1.5% vs entry
STOP_LOSS_COOLDOWN_SEC = 3 * 3600  # no re-buy of a stopped symbol for 3h
DAILY_SOFT_STOP = 0.005        # halve target exposure at -0.5% on the UTC day
DAILY_LOSS_STOP = 0.008        # flatten + halt buys at -0.8% on the UTC day
MIN_TRADE_FRAC = 0.015         # ignore target changes below 1.5% of equity
ROTATION_FRAC = 0.005          # rotation trade size (<=0.5% of equity)
ROTATION_AFTER_SEC = 6 * 3600  # rotate only after 6h without a trade
ROTATION_MAX_ORDERS = 20       # stop rotating after 20 orders total
TARGET_HOURLY_VOL = 0.006      # vol-scaling reference (0.6% hourly stdev)
EMA_FAST, EMA_SLOW = 12, 48    # hourly closes: ~half-day vs ~two-day trend
MOMENTUM_HOURS = 24
ASSET_CLASS = "crypto"
TIME_IN_FORCE = "gtc"
USER_AGENT = "steady-tide-predicted-crypto-week-02"
COMMIT8_RE = re.compile(r"^[0-9a-f]{8}$")
KRAKEN_PAIRS = {"BTC-USD": "XBTUSD", "ETH-USD": "ETHUSD", "SOL-USD": "SOLUSD"}


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}", flush=True)


# --------------------------------------------------------------------------
# Pure signal / allocation logic (unit-tested in test_bot.py)
# --------------------------------------------------------------------------
def ema(values: list[float], period: int) -> float | None:
    if len(values) < period or period <= 0:
        return None
    k = 2.0 / (period + 1.0)
    out = sum(values[:period]) / period
    for value in values[period:]:
        out = value * k + out * (1.0 - k)
    return out


def realized_vol(closes: list[float]) -> float:
    """Stdev of hourly log returns over the supplied closes (0 if too few)."""
    if len(closes) < 8:
        return 0.0
    rets = [math.log(b / a) for a, b in zip(closes, closes[1:]) if a > 0 and b > 0]
    if len(rets) < 7:
        return 0.0
    mean = sum(rets) / len(rets)
    return math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))


def trend_strength(closes: list[float]) -> float:
    """0.0 = stay flat; (0, 1] = fraction of the symbol cap to deploy.

    Requires fast EMA above slow EMA and positive 24h momentum. Strength is
    then scaled down by realized volatility so choppy markets get smaller
    positions (variance is what MPPM gamma=10 punishes).
    """
    if len(closes) < EMA_SLOW + 1:
        return 0.0
    fast, slow = ema(closes, EMA_FAST), ema(closes, EMA_SLOW)
    if fast is None or slow is None or slow <= 0 or fast <= slow:
        return 0.0
    ref = closes[-1 - MOMENTUM_HOURS] if len(closes) > MOMENTUM_HOURS else closes[0]
    if ref <= 0 or closes[-1] <= ref:
        return 0.0
    gap = (fast - slow) / slow
    conviction = min(1.0, 0.45 + gap * 60.0)  # a 1% EMA gap -> full size
    vol = realized_vol(closes[-49:])
    vol_scale = 1.0 if vol <= 0 else max(0.35, min(1.0, TARGET_HOURLY_VOL / vol))
    return conviction * vol_scale


def all_bullish(strengths: dict[str, float]) -> bool:
    """True only when every symbol's trend is up (strength > 0)."""
    return all(strengths.get(sym, 0.0) > 0.0 for sym in SYMBOL_CAPS)


def target_allocations(strengths: dict[str, float]) -> dict[str, float]:
    """Per-symbol target fractions of equity, respecting caps and total cap.

    Caps rise to BTC 20% / ETH 12% / SOL 8% (40% total) only when all three
    symbols are bullish; otherwise BTC 15% / ETH 9% / SOL 6% (30% total).
    Volatility scaling is already inside each strength (see trend_strength).
    """
    bullish = all_bullish(strengths)
    caps = SYMBOL_CAPS_BULLISH if bullish else SYMBOL_CAPS
    max_total = MAX_TOTAL_FRAC_BULLISH if bullish else MAX_TOTAL_FRAC
    targets = {
        sym: caps[sym] * max(0.0, min(1.0, strengths.get(sym, 0.0)))
        for sym in SYMBOL_CAPS
    }
    total = sum(targets.values())
    if total > max_total:
        scale = max_total / total
        targets = {sym: frac * scale for sym, frac in targets.items()}
    return targets


def daily_target_scale(equity: float, day_start_equity: float) -> float:
    """Soft daily stop: halve target exposure at -0.5% vs UTC day-start.

    The hard -0.8% stop is handled separately via the halted flag, which
    flattens everything and blocks buys for the rest of the day.
    """
    if day_start_equity > 0 and equity <= day_start_equity * (1.0 - DAILY_SOFT_STOP):
        return 0.5
    return 1.0


def order_tag(commit8: str, n: int) -> str:
    if not COMMIT8_RE.match(commit8):
        raise ValueError("commit8 must be exactly 8 lowercase hex characters")
    if n < 1:
        raise ValueError("order sequence n must be >= 1")
    return f"mf1.{commit8}.{n}"


def floor_qty(qty: float, decimals: int = 6) -> str:
    scale = 10**decimals
    return f"{math.floor(qty * scale + 1e-9) / scale:.{decimals}f}"


@dataclass
class IntendedOrder:
    symbol: str
    side: str                 # "buy" | "sell"
    notional: float | None    # USD notional for buys (and sell sizing intent)
    qty: str | None           # exact quantity for sells
    reason: str


def decide_orders(
    equity: float,
    positions: dict[str, float],
    qty_text: dict[str, str],
    prices: dict[str, float],
    targets: dict[str, float],
    entries: dict[str, float],
    halted: bool,
    tp_done: dict[str, bool] | None = None,
    cooldown_until: dict[str, float] | None = None,
    now_ts: float | None = None,
) -> list[IntendedOrder]:
    """Turn target allocations into orders, applying TP/SL and anti-churn.

    tp_done marks symbols whose once-per-episode take-profit already fired:
    no second trim, and the rebalance target is capped at the current
    (post-trim) held value so it cannot immediately buy the trim back.
    cooldown_until blocks re-buys after a stop-loss exit for 3 hours.
    """
    tp_done = tp_done or {}
    cooldown_until = cooldown_until or {}
    now = time.time() if now_ts is None else now_ts
    orders: list[IntendedOrder] = []
    if equity <= 0:
        return orders
    for symbol in SYMBOL_CAPS:
        price = prices.get(symbol, 0.0)
        if price <= 0 or not math.isfinite(price):
            continue  # never trade a symbol we cannot price
        held_qty = positions.get(symbol, 0.0)
        held_value = held_qty * price
        entry = entries.get(symbol, 0.0)

        # Stop-loss / take-profit bands override the allocation target.
        if held_qty > 0 and entry > 0:
            change = price / entry - 1.0
            if change <= -STOP_LOSS:
                orders.append(IntendedOrder(symbol, "sell", held_value,
                                            qty_text.get(symbol) or floor_qty(held_qty),
                                            f"stop-loss {change:+.2%} vs entry"))
                continue
            if (change >= TAKE_PROFIT and not tp_done.get(symbol)
                    and held_value >= equity * MIN_TRADE_FRAC):
                trim_qty = held_qty * TAKE_PROFIT_TRIM_FRAC
                if float(floor_qty(trim_qty)) > 0:
                    orders.append(IntendedOrder(
                        symbol, "sell", trim_qty * price, floor_qty(trim_qty),
                        f"take-profit trim {change:+.2%} vs entry"))
                    continue

        target_value = 0.0 if halted else equity * targets.get(symbol, 0.0)
        if tp_done.get(symbol) and held_qty > 0:
            # Post-trim ceiling: never buy back above the current held
            # (post-trim) weight while tp_done; trims/exits still allowed.
            target_value = min(target_value, held_value)
        delta = target_value - held_value
        if abs(delta) < equity * MIN_TRADE_FRAC:
            continue  # anti-churn: too small to be worth fees/variance
        if delta > 0:
            if halted:
                continue
            if now < cooldown_until.get(symbol, 0.0):
                continue  # stop-loss cooldown: no re-buy for 3h after exit
            orders.append(IntendedOrder(symbol, "buy", delta, None,
                                        f"raise to {targets.get(symbol, 0.0):.1%} of equity"))
        elif held_qty > 0:
            if target_value <= 0:
                qty = qty_text.get(symbol) or floor_qty(held_qty)
                orders.append(IntendedOrder(symbol, "sell", held_value, qty,
                                            "trend off / halted: exit to flat"))
            else:
                sell_qty = min(held_qty, abs(delta) / price)
                if float(floor_qty(sell_qty)) > 0:
                    orders.append(IntendedOrder(symbol, "sell", abs(delta),
                                                floor_qty(sell_qty),
                                                f"trim to {targets.get(symbol, 0.0):.1%} of equity"))
    return orders


def rotation_order(
    equity: float,
    positions: dict[str, float],
    qty_text: dict[str, str],
    prices: dict[str, float],
    halted: bool,
    orders_placed: int,
    last_trade_ts: float,
    first_seen_ts: float,
    now_ts: float,
    tp_done: dict[str, bool] | None = None,
    cooldown_until: dict[str, float] | None = None,
) -> IntendedOrder | None:
    """Tiny periodic trade so a flat week still clears the >=10 fills gate.

    At most every 6h, <=0.5% of equity, stops after 20 orders total, and
    never during a daily halt. A rotation buy also respects the BTC
    stop-loss cooldown and the post-take-profit no-buy-back ceiling.
    """
    if halted or equity <= 0 or orders_placed >= ROTATION_MAX_ORDERS:
        return None
    reference = last_trade_ts or first_seen_ts
    if reference <= 0 or now_ts - reference < ROTATION_AFTER_SEC:
        return None
    price = prices.get("BTC-USD", 0.0)
    if price <= 0:
        return None
    held_qty = positions.get("BTC-USD", 0.0)
    held_value = held_qty * price
    size = equity * ROTATION_FRAC
    if held_value >= size * 2:
        sell_qty = min(held_qty, (size / 2.0) / price)
        if float(floor_qty(sell_qty)) > 0:
            return IntendedOrder("BTC-USD", "sell", size / 2.0, floor_qty(sell_qty),
                                 "rotation trim (fill-count upkeep)")
        return None
    if now_ts < (cooldown_until or {}).get("BTC-USD", 0.0):
        return None  # stop-loss cooldown blocks rotation re-buys too
    if (tp_done or {}).get("BTC-USD") and held_qty > 0:
        return None  # do not buy back above the post-trim level
    return IntendedOrder("BTC-USD", "buy", size, None,
                         "rotation buy (fill-count upkeep)")


# --------------------------------------------------------------------------
# Persisted state: sequence n, daily-stop bookkeeping, entries, fill upkeep
# --------------------------------------------------------------------------
@dataclass
class BotState:
    seq: int = 0
    orders_placed: int = 0
    day: str = ""
    day_start_equity: float = 0.0
    halted_day: str = ""
    entries: dict[str, float] = field(default_factory=dict)
    tp_done: dict[str, bool] = field(default_factory=dict)
    cooldown_until: dict[str, float] = field(default_factory=dict)
    last_trade_ts: float = 0.0
    first_seen_ts: float = 0.0

    @classmethod
    def load(cls, path: Path) -> "BotState":
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        state = cls()
        for key in ("seq", "orders_placed"):
            setattr(state, key, int(raw.get(key) or 0))
        for key in ("day", "halted_day"):
            setattr(state, key, str(raw.get(key) or ""))
        for key in ("day_start_equity", "last_trade_ts", "first_seen_ts"):
            setattr(state, key, float(raw.get(key) or 0.0))
        entries = raw.get("entries") or {}
        state.entries = {str(k): float(v) for k, v in entries.items() if float(v) > 0}
        tp_done = raw.get("tp_done") or {}
        if isinstance(tp_done, dict):
            state.tp_done = {str(k): True for k, v in tp_done.items() if v}
        elif isinstance(tp_done, (list, tuple)):
            state.tp_done = {str(k): True for k in tp_done}
        cooldown = raw.get("cooldown_until") or {}
        if isinstance(cooldown, dict):
            state.cooldown_until = {
                str(k): float(v) for k, v in cooldown.items() if float(v) > 0
            }
        return state

    def save(self, path: Path) -> None:
        payload = {
            "seq": self.seq, "orders_placed": self.orders_placed, "day": self.day,
            "day_start_equity": self.day_start_equity, "halted_day": self.halted_day,
            "entries": self.entries, "tp_done": self.tp_done,
            "cooldown_until": self.cooldown_until,
            "last_trade_ts": self.last_trade_ts,
            "first_seen_ts": self.first_seen_ts,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def next_tag(self, commit8: str, path: Path) -> str:
        """Allocate the next order tag and persist BEFORE sending the order."""
        self.seq += 1
        self.save(path)
        return order_tag(commit8, self.seq)


# --------------------------------------------------------------------------
# HTTP helpers (stdlib only; keys only ever in the Authorization header)
# --------------------------------------------------------------------------
def fetch_json(url: str, api_key: str = "", payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = Request(url, data=data, method="GET" if payload is None else "POST", headers=headers)
    try:
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} {url.split('?')[0]}: {body[:300]}") from exc
    except URLError as exc:
        raise RuntimeError(f"network error {url.split('?')[0]}: {exc.reason}") from exc


def kraken_prices_and_closes(symbols: list[str]) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Spot mid prices (Ticker) and hourly closes (OHLC) from Kraken public API."""
    prices: dict[str, float] = {}
    closes: dict[str, list[float]] = {}
    query = ",".join(s.replace("-", "/") for s in symbols)
    doc = fetch_json(f"https://api.kraken.com/0/public/Ticker?assetVersion=1&pair={query}")
    result = doc.get("result") or {}
    for symbol in symbols:
        ticker = result.get(symbol.replace("-", "/"))
        if ticker:
            ask, bid = float(ticker["a"][0]), float(ticker["b"][0])
            if ask > 0 and bid > 0:
                prices[symbol] = (ask + bid) / 2.0
    for symbol in symbols:
        pair = KRAKEN_PAIRS.get(symbol)
        if not pair:
            continue
        try:
            doc = fetch_json(f"https://api.kraken.com/0/public/OHLC?pair={pair}&interval=60")
            series = next((v for k, v in (doc.get("result") or {}).items() if k != "last"), None)
            if series:
                closes[symbol] = [float(candle[4]) for candle in series if float(candle[4]) > 0]
        except Exception as exc:  # one symbol's history failing must not kill the cycle
            log(f"{symbol} OHLC unavailable ({exc}); treating trend as flat")
    return prices, closes


def resolve_commit8(cli_value: str, dry_run: bool) -> str:
    for candidate in (cli_value, os.environ.get("COMMIT8", ""), os.environ.get("RACE_COMMIT8", "")):
        value = candidate.strip().lower()
        if value:
            if not COMMIT8_RE.match(value):
                raise RuntimeError("COMMIT8 must be exactly 8 hex characters")
            return value
    commit_file = Path(__file__).resolve().parent / "COMMIT8"
    if commit_file.is_file():
        value = commit_file.read_text(encoding="utf-8").strip().lower()
        if COMMIT8_RE.match(value):
            return value
        raise RuntimeError("COMMIT8 file does not contain 8 hex characters")
    if dry_run:
        log("WARNING: no COMMIT8 set; dry-run tags use placeholder 00000000")
        return "00000000"
    raise RuntimeError("set COMMIT8 (env, --commit8, or COMMIT8 file) before live trading")


# --------------------------------------------------------------------------
# One strategy cycle
# --------------------------------------------------------------------------
@dataclass
class Config:
    base_url: str
    api_key: str
    commit8: str
    state_path: Path
    dry_run: bool
    equity_override: float | None = None
    price_overrides: dict[str, float] = field(default_factory=dict)


def run_cycle(cfg: Config, state: BotState) -> list[IntendedOrder]:
    now = time.time()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    if not state.first_seen_ts:
        state.first_seen_ts = now

    # --- account / positions -------------------------------------------------
    positions: dict[str, float] = {}
    qty_text: dict[str, str] = {}
    if cfg.equity_override is not None:
        equity = cfg.equity_override
        log(f"simulated equity ${equity:,.2f} (no positions)")
    elif cfg.api_key:
        account = fetch_json(f"{cfg.base_url}/v1/account", cfg.api_key)
        equity = float(account.get("equity") or account.get("cash") or 0.0)
        pos_doc = fetch_json(f"{cfg.base_url}/v1/positions", cfg.api_key)
        for item in pos_doc.get("items", []) if isinstance(pos_doc, dict) else []:
            sym = str(item.get("symbol", ""))
            qty = float(item.get("qty") or 0.0)
            if sym in SYMBOL_CAPS and qty > 0:
                positions[sym] = qty
                qty_text[sym] = str(item.get("qty"))
                avg = item.get("avg_entry_price") or item.get("entry_price") or item.get("average_price")
                if avg and sym not in state.entries:
                    state.entries[sym] = float(avg)
    else:
        equity = 10_000.0
        log("dry-run without CT_API_KEY: simulated equity $10,000.00, no positions")
    if not math.isfinite(equity) or equity <= 0:
        raise RuntimeError("account equity unavailable or non-positive")
    # A fully closed position ends its episode: clear its take-profit flag
    # so the next position can take profit again. (Cooldowns persist.)
    for sym in list(state.tp_done):
        if positions.get(sym, 0.0) <= 0:
            state.tp_done.pop(sym, None)

    # --- daily loss stop bookkeeping ----------------------------------------
    if state.day != today:
        state.day, state.day_start_equity = today, equity
    halted = state.halted_day == today
    if not halted and state.day_start_equity > 0 and equity <= state.day_start_equity * (1.0 - DAILY_LOSS_STOP):
        halted = True
        state.halted_day = today
        log(f"DAILY LOSS STOP hit (equity ${equity:,.2f} vs day-start "
            f"${state.day_start_equity:,.2f}); flattening, no buys today")

    # --- prices & signals -----------------------------------------------------
    if cfg.price_overrides:
        prices = dict(cfg.price_overrides)
        closes = {sym: [prices[sym]] * (EMA_SLOW + 2) for sym in prices if sym in SYMBOL_CAPS}
        log("using --prices overrides (flat synthetic history => trend strength 0)")
    else:
        prices, closes = kraken_prices_and_closes(list(SYMBOL_CAPS))
    strengths = {sym: trend_strength(closes.get(sym, [])) for sym in SYMBOL_CAPS}
    targets = target_allocations(strengths)
    scale = daily_target_scale(equity, state.day_start_equity)
    if scale < 1.0 and not halted:
        log(f"SOFT DAILY STOP: equity ${equity:,.2f} is >=0.5% below day-start "
            f"${state.day_start_equity:,.2f}; halving target exposure")
        targets = {sym: frac * scale for sym, frac in targets.items()}
    deployed = sum(positions.get(s, 0.0) * prices.get(s, 0.0) for s in SYMBOL_CAPS)
    log(f"equity ${equity:,.2f} deployed ${deployed:,.2f} ({deployed / equity:.1%}) "
        f"halted={halted} orders_placed={state.orders_placed}")
    for sym in SYMBOL_CAPS:
        log(f"  {sym} price={prices.get(sym, 0.0):,.2f} strength={strengths[sym]:.2f} "
            f"target={targets[sym]:.1%} held_qty={positions.get(sym, 0.0)}")

    orders = decide_orders(equity, positions, qty_text, prices, targets,
                           state.entries, halted, tp_done=state.tp_done,
                           cooldown_until=state.cooldown_until, now_ts=now)
    if not orders:
        rotation = rotation_order(equity, positions, qty_text, prices, halted,
                                  state.orders_placed, state.last_trade_ts,
                                  state.first_seen_ts, now,
                                  tp_done=state.tp_done,
                                  cooldown_until=state.cooldown_until)
        if rotation is not None:
            orders = [rotation]
    if not orders:
        log("no trades this cycle")
        if not cfg.dry_run:
            state.save(cfg.state_path)
        return orders

    # --- execute (or print, in dry-run) ---------------------------------------
    for intended in orders:
        tag = order_tag(cfg.commit8, state.seq + 1) if cfg.dry_run else state.next_tag(cfg.commit8, cfg.state_path)
        if cfg.dry_run:
            state.seq += 1  # keep tags distinct within a dry-run printout
        payload: dict[str, Any] = {
            "client_order_id": tag,
            "symbol": intended.symbol,
            "asset_class": ASSET_CLASS,
            "side": intended.side,
            "type": "market",
            "time_in_force": TIME_IN_FORCE,
        }
        if intended.side == "buy":
            payload["notional"] = f"{intended.notional:.2f}"
            size = f"${intended.notional:,.2f}"
        else:
            payload["qty"] = intended.qty
            size = f"qty {intended.qty}"
        if cfg.dry_run:
            log(f"DRY-RUN would {intended.side} {size} {intended.symbol} "
                f"id={tag} ({intended.reason})")
            continue
        try:
            accepted = fetch_json(f"{cfg.base_url}/v1/orders", cfg.api_key, payload)
        except RuntimeError as exc:
            log(f"{intended.symbol} order refused/failed, continuing: {exc}")
            continue
        order = accepted.get("order") if isinstance(accepted, dict) else {}
        receipt = accepted.get("receipt") if isinstance(accepted, dict) else {}
        state.orders_placed += 1
        state.last_trade_ts = time.time()
        price = prices.get(intended.symbol, 0.0)
        if intended.side == "buy" and price > 0:
            held_value = positions.get(intended.symbol, 0.0) * price
            old_entry = state.entries.get(intended.symbol, price)
            total = held_value + (intended.notional or 0.0)
            state.entries[intended.symbol] = (
                (held_value * old_entry + (intended.notional or 0.0) * price) / total
                if total > 0 else price
            )
        elif intended.side == "sell" and "take-profit" in intended.reason:
            state.tp_done[intended.symbol] = True  # once per position episode
        elif intended.side == "sell" and "stop-loss" in intended.reason:
            state.entries.pop(intended.symbol, None)
            state.tp_done.pop(intended.symbol, None)  # episode fully closed
            state.cooldown_until[intended.symbol] = (
                time.time() + STOP_LOSS_COOLDOWN_SEC)
        elif intended.side == "sell" and "exit" in intended.reason:
            state.entries.pop(intended.symbol, None)
            state.tp_done.pop(intended.symbol, None)  # episode fully closed
        log(f"{intended.side} {size} {intended.symbol} id={tag} "
            f"order={(receipt or {}).get('order_id') or (order or {}).get('id', '')} "
            f"status={(order or {}).get('status', 'accepted')} ({intended.reason})")
    if not cfg.dry_run:
        state.save(cfg.state_path)
    return orders


def parse_price_overrides(raw: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for pair in raw.split(","):
        if "=" in pair:
            sym, val = pair.split("=", 1)
            price = float(val.strip())
            if sym.strip() and math.isfinite(price) and price > 0:
                out[sym.strip()] = price
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Steady Tide bot (predicted-crypto-week-02)")
    parser.add_argument("--once", action="store_true", help="run one cycle and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="print intended orders without sending any")
    parser.add_argument("--interval", type=int, default=int(os.environ.get("POLL_INTERVAL_SEC", "300")),
                        help="loop interval seconds (default 300)")
    parser.add_argument("--commit8", default="", help="first 8 hex chars of submitted commit")
    parser.add_argument("--equity", type=float, default=None,
                        help="simulate this equity (offline dry-run; no positions)")
    parser.add_argument("--prices", default="",
                        help="offline price overrides, e.g. BTC-USD=97000,ETH-USD=3400")
    args = parser.parse_args(argv)

    api_key = os.environ.get("CT_API_KEY", "").strip()
    if not api_key and not args.dry_run:
        print("CT_API_KEY is required for live trading (or use --dry-run)", file=sys.stderr)
        return 2
    try:
        commit8 = resolve_commit8(args.commit8, args.dry_run)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    base_url = (os.environ.get("PREDICTED_API_URL", "").strip()
                or os.environ.get("CT_API_URL", "").strip()
                or "https://api.predicted.gg").rstrip("/")
    state_path = Path(os.environ.get("BOT_STATE_FILE", "").strip()
                      or Path(__file__).resolve().parent / "bot_state.json")
    cfg = Config(base_url=base_url, api_key=api_key, commit8=commit8,
                 state_path=state_path, dry_run=args.dry_run,
                 equity_override=args.equity,
                 price_overrides=parse_price_overrides(args.prices))
    state = BotState.load(state_path)
    log(f"Steady Tide starting: dry_run={args.dry_run} commit8={commit8} "
        f"symbols={','.join(SYMBOL_CAPS)} max_deployed={MAX_TOTAL_FRAC:.0%} "
        f"({MAX_TOTAL_FRAC_BULLISH:.0%} if all bullish)")
    while True:
        try:
            run_cycle(cfg, state)
        except Exception as exc:  # a failed cycle must never kill the loop
            log(f"cycle error (skipped): {exc}")
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(max(30, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
