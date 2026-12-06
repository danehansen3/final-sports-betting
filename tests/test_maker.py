"""Maker backtest: fills come only from trades after the decision, before tip, under the stated rule."""

import numpy as np
import pandas as pd
import pytest

from sports_betting.props import maker

TIP = pd.Timestamp("2026-12-01 00:30", tz="UTC")


def _market(mid=1, bid=0.40, ask=0.44, payout=1.0):
    return pd.DataFrame({"market_id": [mid], "game_id": [1], "player_id": [1], "stat": ["pts"], "season": [2027],
                         "scheduled_at": [TIP], "quote_at": [TIP - pd.Timedelta(minutes=90)], "bid": [bid],
                         "ask": [ask], "mid": [(bid + ask) / 2], "close_mid": [0.50], "payout": [payout]})


def _trades(rows):
    return pd.DataFrame([{"market_id": 1, "traded_at": TIP + pd.Timedelta(minutes=m), "yes_price": p,
                          "count": 10.0, "taker_side": s} for m, p, s in rows])


def test_fills_only_after_decision_and_before_tip():
    cfg = maker.MakerConfig(minutes_before_tip=60, placement="join", fill_rule="through")
    q = maker.quotes(_market(), cfg)
    t = _trades([(-70, 0.38, "no")])  # between the quote candle and the decision, through our bid
    f = maker.first_fill(q, t, cfg)
    assert f.moved.iloc[0]  # the book traded through our bid before we posted: skip, don't count a fill
    t = _trades([(-30, 0.39, "no"), (5, 0.30, "no"), (-10, 0.46, "yes")])
    f = maker.first_fill(q, t, cfg)
    assert not f.moved.iloc[0]
    assert f.bid_fill_at.iloc[0] == TIP - pd.Timedelta(minutes=30)  # in-game trade at 0.30 is ignored
    assert f.ask_fill_at.iloc[0] == TIP - pd.Timedelta(minutes=10)


def test_through_vs_touch_and_pnl():
    t = _trades([(-30, 0.40, "no"), (-20, 0.44, "yes")])  # prints exactly at our prices
    through = maker.MakerConfig(fill_rule="through")
    f = maker.first_fill(maker.quotes(_market(), through), t, through)
    assert f.bid_fill_at.isna().all() and f.ask_fill_at.isna().all()  # touching isn't clearing the level
    touch = maker.MakerConfig(fill_rule="touch")
    x = maker.fills(maker.first_fill(maker.quotes(_market(), touch), t, touch)).set_index("side")
    fee = 0.0175 * 0.40 * 0.60
    assert x.loc["yes", "pnl"] == pytest.approx(1.0 - 0.40 - fee)   # bought YES at 0.40, settled YES
    assert x.loc["no", "pnl"] == pytest.approx(0.0 - 0.56 - 0.0175 * 0.56 * 0.44)  # bought NO at 0.56
    assert x.loc["yes", "clv"] == pytest.approx(0.10) and x.both_sides.all()


def test_improve_steps_inside_wide_spreads_only():
    q = maker.quotes(pd.concat([_market(1, 0.40, 0.44), _market(2, 0.40, 0.42)], ignore_index=True), maker.MakerConfig(placement="improve"))
    assert np.allclose(q.q_bid, [0.41, 0.40]) and np.allclose(q.q_ask, [0.43, 0.42])
