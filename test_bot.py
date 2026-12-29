"""Unit tests for Steady Tide (predicted-crypto-week-02). Stdlib unittest only.

Run: python3 -m unittest test_bot -v
"""

from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import bind
import bot


def rising_closes(n: int = 80, start: float = 100.0, step: float = 0.0015) -> list[float]:
    return [start * (1.0 + step) ** i for i in range(n)]


def falling_closes(n: int = 80, start: float = 100.0, step: float = 0.0015) -> list[float]:
    return [start * (1.0 - step) ** i for i in range(n)]


class SignalTests(unittest.TestCase):
    def test_rising_trend_gives_positive_strength(self):
        self.assertGreater(bot.trend_strength(rising_closes()), 0.0)

    def test_falling_trend_stays_flat(self):
        self.assertEqual(bot.trend_strength(falling_closes()), 0.0)

    def test_flat_market_stays_flat(self):
        self.assertEqual(bot.trend_strength([100.0] * 80), 0.0)

    def test_insufficient_history_stays_flat(self):
        self.assertEqual(bot.trend_strength(rising_closes(20)), 0.0)

    def test_high_volatility_scales_strength_down(self):
        calm = bot.trend_strength(rising_closes())
        choppy = [c * (1.03 if i % 2 else 0.97) for i, c in enumerate(rising_closes())]
        self.assertLess(bot.trend_strength(choppy), calm)

    def test_ema_and_vol_helpers(self):
        self.assertAlmostEqual(bot.ema([10.0] * 20, 5), 10.0)
        self.assertIsNone(bot.ema([1.0, 2.0], 5))
        self.assertEqual(bot.realized_vol([100.0] * 30), 0.0)
        self.assertGreater(bot.realized_vol(rising_closes()), 0.0)


class AllocationTests(unittest.TestCase):
    def test_all_bullish_raises_caps_to_40pct(self):
        targets = bot.target_allocations({"BTC-USD": 1.0, "ETH-USD": 1.0, "SOL-USD": 1.0})
        self.assertAlmostEqual(targets["BTC-USD"], 0.20)
        self.assertAlmostEqual(targets["ETH-USD"], 0.12)
        self.assertAlmostEqual(targets["SOL-USD"], 0.08)
        self.assertAlmostEqual(sum(targets.values()), 0.40)
        self.assertLessEqual(sum(targets.values()), bot.MAX_TOTAL_FRAC_BULLISH + 1e-12)

    def test_not_all_bullish_keeps_30pct_caps(self):
        # SOL flat -> base caps even at full BTC/ETH strength.
        targets = bot.target_allocations({"BTC-USD": 1.0, "ETH-USD": 1.0, "SOL-USD": 0.0})
        self.assertAlmostEqual(targets["BTC-USD"], 0.15)
        self.assertAlmostEqual(targets["ETH-USD"], 0.09)
        self.assertEqual(targets["SOL-USD"], 0.0)
        self.assertLessEqual(sum(targets.values()), bot.MAX_TOTAL_FRAC + 1e-12)

    def test_all_bullish_partial_strength_scales_within_raised_caps(self):
        targets = bot.target_allocations({"BTC-USD": 0.5, "ETH-USD": 0.5, "SOL-USD": 0.5})
        self.assertAlmostEqual(targets["BTC-USD"], 0.10)
        self.assertAlmostEqual(targets["ETH-USD"], 0.06)
        self.assertAlmostEqual(targets["SOL-USD"], 0.04)

    def test_zero_strength_means_all_cash(self):
        targets = bot.target_allocations({})
        self.assertTrue(all(v == 0.0 for v in targets.values()))

    def test_strength_is_clamped(self):
        targets = bot.target_allocations({"BTC-USD": 5.0, "ETH-USD": -1.0})
        self.assertAlmostEqual(targets["BTC-USD"], 0.15)
        self.assertEqual(targets["ETH-USD"], 0.0)


class OrderTagTests(unittest.TestCase):
    def test_tag_format(self):
        self.assertEqual(bot.order_tag("0123abcd", 7), "mf1.0123abcd.7")

    def test_tag_rejects_bad_commit8(self):
        for bad in ("xyz", "0123abcg", "0123abcde", ""):
            with self.assertRaises(ValueError):
                bot.order_tag(bad, 1)

    def test_tag_rejects_non_positive_n(self):
        with self.assertRaises(ValueError):
            bot.order_tag("0123abcd", 0)

    def test_sequence_persists_across_restarts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = bot.BotState()
            self.assertEqual(state.next_tag("deadbeef", path), "mf1.deadbeef.1")
            self.assertEqual(state.next_tag("deadbeef", path), "mf1.deadbeef.2")
            reloaded = bot.BotState.load(path)
            self.assertEqual(reloaded.next_tag("deadbeef", path), "mf1.deadbeef.3")


class DecideOrdersTests(unittest.TestCase):
    equity = 10_000.0
    prices = {"BTC-USD": 100_000.0, "ETH-USD": 3_000.0, "SOL-USD": 150.0}

    def decide(self, positions=None, targets=None, entries=None, halted=False,
               tp_done=None, cooldown_until=None, now_ts=1_000_000.0):
        positions = positions or {}
        qty_text = {s: repr(q) for s, q in positions.items()}
        return bot.decide_orders(self.equity, positions, qty_text, self.prices,
                                 targets or {}, entries or {}, halted,
                                 tp_done=tp_done, cooldown_until=cooldown_until,
                                 now_ts=now_ts)

    def test_buy_up_to_target_notional(self):
        orders = self.decide(targets={"BTC-USD": 0.15})
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].side, "buy")
        self.assertAlmostEqual(orders[0].notional, 1_500.0)
        # single order far below the venue's 25%-of-equity limit
        self.assertLess(orders[0].notional, 0.25 * self.equity)

    def test_anti_churn_ignores_small_delta(self):
        held = {"BTC-USD": 0.0149}  # $1,490 held vs $1,500 target: 0.1% of equity
        self.assertEqual(self.decide(positions=held, targets={"BTC-USD": 0.15}), [])

    def test_trend_off_exits_fully_with_exact_qty(self):
        orders = self.decide(positions={"ETH-USD": 0.3}, targets={"ETH-USD": 0.0})
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].side, "sell")
        self.assertEqual(orders[0].qty, "0.3")

    def test_stop_loss_overrides_bullish_target(self):
        orders = self.decide(positions={"BTC-USD": 0.01},
                             targets={"BTC-USD": 0.15},
                             entries={"BTC-USD": 102_000.0})  # -1.96% vs entry
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].side, "sell")
        self.assertIn("stop-loss", orders[0].reason)

    def test_take_profit_trims_quarter(self):
        orders = self.decide(positions={"BTC-USD": 0.02},
                             targets={"BTC-USD": 0.15},
                             entries={"BTC-USD": 97_000.0})  # +3.09% vs entry
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].side, "sell")
        self.assertAlmostEqual(float(orders[0].qty), 0.005)  # 25% of 0.02

    def test_take_profit_only_once_per_episode(self):
        # tp_done set: no second trim, and no buy-back above post-trim level
        # (held $1,500 after trim vs $2,000 target would otherwise buy $500).
        orders = self.decide(positions={"BTC-USD": 0.015},
                             targets={"BTC-USD": 0.20},
                             entries={"BTC-USD": 97_000.0},
                             tp_done={"BTC-USD": True})
        self.assertEqual(orders, [])

    def test_tp_done_still_allows_trim_down_and_exit(self):
        orders = self.decide(positions={"BTC-USD": 0.015},
                             targets={"BTC-USD": 0.0},
                             entries={"BTC-USD": 97_000.0},
                             tp_done={"BTC-USD": True})
        self.assertEqual(len(orders), 1)
        self.assertEqual(orders[0].side, "sell")

    def test_stop_loss_cooldown_blocks_rebuy_for_3h(self):
        now = 1_000_000.0
        blocked = self.decide(targets={"BTC-USD": 0.15},
                              cooldown_until={"BTC-USD": now + 3 * 3600},
                              now_ts=now)
        self.assertEqual(blocked, [])
        # Other symbols unaffected; BTC allowed again after cooldown expires.
        allowed = self.decide(targets={"BTC-USD": 0.15, "ETH-USD": 0.09},
                              cooldown_until={"BTC-USD": now - 1},
                              now_ts=now)
        self.assertEqual({o.symbol for o in allowed}, {"BTC-USD", "ETH-USD"})

    def test_halted_flattens_and_never_buys(self):
        orders = self.decide(positions={"SOL-USD": 4.0},
                             targets={"BTC-USD": 0.15, "SOL-USD": 0.06},
                             halted=True)
        self.assertTrue(all(o.side == "sell" for o in orders))
        self.assertEqual([o.symbol for o in orders], ["SOL-USD"])

    def test_unpriced_symbol_is_never_traded(self):
        orders = bot.decide_orders(self.equity, {}, {},
                                   {"BTC-USD": 0.0}, {"BTC-USD": 0.15}, {}, False)
        self.assertEqual(orders, [])


class DailyStopTests(unittest.TestCase):
    def test_soft_stop_halves_at_minus_half_percent(self):
        self.assertEqual(bot.daily_target_scale(10_000.0, 10_000.0), 1.0)
        self.assertEqual(bot.daily_target_scale(9_951.0, 10_000.0), 1.0)   # -0.49%
        self.assertEqual(bot.daily_target_scale(9_950.0, 10_000.0), 0.5)   # -0.5%
        self.assertEqual(bot.daily_target_scale(9_900.0, 10_000.0), 0.5)   # past soft, pre-hard
        self.assertEqual(bot.daily_target_scale(9_000.0, 0.0), 1.0)        # no baseline

    def test_tp_done_and_cooldown_persist_in_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = bot.BotState()
            state.tp_done["BTC-USD"] = True
            state.cooldown_until["ETH-USD"] = 1_234_567.0
            state.save(path)
            reloaded = bot.BotState.load(path)
            self.assertEqual(reloaded.tp_done, {"BTC-USD": True})
            self.assertEqual(reloaded.cooldown_until, {"ETH-USD": 1_234_567.0})


class RotationTests(unittest.TestCase):
    prices = {"BTC-USD": 100_000.0}

    def rotate(self, **kw):
        defaults = dict(equity=10_000.0, positions={}, qty_text={}, prices=self.prices,
                        halted=False, orders_placed=3, last_trade_ts=0.0,
                        first_seen_ts=1_000.0, now_ts=1_000.0 + 19 * 3600)
        defaults.update(kw)
        return bot.rotation_order(**defaults)

    def test_rotation_buy_after_quiet_stretch(self):
        order = self.rotate()
        self.assertIsNotNone(order)
        self.assertEqual((order.side, order.symbol), ("buy", "BTC-USD"))
        self.assertAlmostEqual(order.notional, 50.0)  # 0.5% of equity
        self.assertLessEqual(order.notional, 0.005 * 10_000.0)

    def test_rotation_after_6h_not_before(self):
        self.assertIsNone(self.rotate(now_ts=1_000.0 + 6 * 3600 - 1))
        self.assertIsNotNone(self.rotate(now_ts=1_000.0 + 6 * 3600))

    def test_no_rotation_when_recently_traded(self):
        self.assertIsNone(self.rotate(last_trade_ts=1_000.0 + 18 * 3600))

    def test_no_rotation_once_fill_count_is_comfortable(self):
        self.assertEqual(bot.ROTATION_MAX_ORDERS, 20)
        self.assertIsNotNone(self.rotate(orders_placed=19))
        self.assertIsNone(self.rotate(orders_placed=bot.ROTATION_MAX_ORDERS))

    def test_no_rotation_buy_during_cooldown_or_after_tp(self):
        now = 1_000.0 + 19 * 3600
        self.assertIsNone(self.rotate(cooldown_until={"BTC-USD": now + 3600}))
        self.assertIsNone(self.rotate(positions={"BTC-USD": 0.0001},
                                      qty_text={"BTC-USD": "0.0001"},
                                      tp_done={"BTC-USD": True}))

    def test_no_rotation_while_halted(self):
        self.assertIsNone(self.rotate(halted=True))

    def test_rotation_trims_instead_of_adding_when_holding(self):
        order = self.rotate(positions={"BTC-USD": 0.01}, qty_text={"BTC-USD": "0.01"})
        self.assertEqual(order.side, "sell")
        self.assertLessEqual(order.notional, 50.0)  # <=0.5% of equity


class BindTests(unittest.TestCase):
    def test_nonce_shape_and_determinism(self):
        nonce = bind.compute_bind_nonce("predicted-crypto-week-02", "acct123", "agt_xyz")
        self.assertRegex(nonce, r"^mf1:[a-z2-7]{40}$")
        self.assertEqual(nonce, bind.compute_bind_nonce("predicted-crypto-week-02", "acct123", "agt_xyz"))
        self.assertNotEqual(nonce, bind.compute_bind_nonce("predicted-crypto-week-02", "acct124", "agt_xyz"))

    def test_bind_order_fields_match_spec(self):
        req = bind.bind_order_request("mf1:" + "a" * 40)
        self.assertEqual(req["symbol"], "BTC-USD")
        self.assertEqual(req["asset_class"], "crypto")
        self.assertEqual(req["side"], "buy")
        self.assertEqual(req["type"], "limit")
        self.assertEqual(req["qty"], "0.0001")
        self.assertEqual(req["limit_price"], "1")
        self.assertEqual(req["time_in_force"], "gtc")
        self.assertEqual(req["client_order_id"], "mf1:" + "a" * 40)


class FloorQtyTests(unittest.TestCase):
    def test_rounds_down(self):
        self.assertEqual(bot.floor_qty(0.1234567), "0.123456")
        self.assertTrue(math.isclose(float(bot.floor_qty(2.0)), 2.0))


if __name__ == "__main__":
    unittest.main()
