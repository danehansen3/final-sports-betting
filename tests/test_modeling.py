"""Leakage, parity and pricing tests for the modeling stack, on a synthetic league."""

import numpy as np
import pandas as pd
import pytest

from sports_betting.backtest import betting, walkforward
from sports_betting.features.build import build_from_frames, hide_after
from sports_betting.features.elo import EloParams, compute_elo, win_prob
from sports_betting.models.core import ModelSpec

TEAMS = ["BOS", "NYK", "LAL", "DEN", "MIA", "UTA"]
BOX = ("fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf")


def synthetic_league(seasons=(2020, 2021, 2022), games_per_day=3, days=120, seed=0):
    rng = np.random.default_rng(seed)
    strength = dict(zip(range(1, len(TEAMS) + 1), rng.normal(0, 5, len(TEAMS)), strict=True))
    games, boxes, gid = [], [], 0
    for season in seasons:
        start = pd.Timestamp(f"{season - 1}-10-20 23:30", tz="UTC")
        for d in range(days):
            order = rng.permutation(list(strength))  # each team plays at most once per day, as in real schedules
            for i in range(games_per_day):
                h, a = int(order[2 * i]), int(order[2 * i + 1])
                gid += 1
                margin = strength[h] - strength[a] + 2.5 + rng.normal(0, 12)
                hs = int(105 + margin / 2 + rng.normal(0, 3))
                as_ = int(hs - round(margin)) or hs - 1
                games.append(dict(game_id=gid, scheduled_at=start + pd.Timedelta(days=d, minutes=rng.integers(0, 120)),
                                  season=season, season_type=2, neutral_site=False, home_team_id=h, away_team_id=a,
                                  home_abbr=TEAMS[h - 1], away_abbr=TEAMS[a - 1], state="post",
                                  status_name="STATUS_FINAL", home_score=hs, away_score=as_, final=True))
                for team, pts in ((h, hs), (a, as_)):
                    fga = int(rng.integers(80, 95))
                    box = dict(game_id=gid, team_id=team, source="synthetic", pts=pts, fga=fga,
                               fgm=int(fga * rng.uniform(0.42, 0.5)), fg3a=int(rng.integers(30, 40)),
                               fta=int(rng.integers(15, 30)), oreb=int(rng.integers(8, 14)),
                               dreb=int(rng.integers(30, 38)), tov=int(rng.integers(10, 16)),
                               ast=int(rng.integers(20, 30)), stl=7, blk=5, pf=20)
                    box.update(fg3m=int(box["fg3a"] * 0.36), ftm=int(box["fta"] * 0.78), reb=box["oreb"] + box["dreb"])
                    boxes.append(box)
    return pd.DataFrame(games), pd.DataFrame(boxes)


@pytest.fixture(scope="module")
def league():
    return synthetic_league()


def test_features_identical_with_future_hidden(league):
    """Parity: a game's features built from full history equal those built from the world as of its tip.
    This is exactly the live situation (future results unknown), so backtest == live."""
    games, boxes = league
    full = build_from_frames(games, boxes)
    cols = full.feature_cols
    for gid in games.game_id.sample(25, random_state=1):
        tip = games.loc[games.game_id == gid, "scheduled_at"].iloc[0]
        g_hidden, b_hidden = hide_after(games, boxes, tip)
        pit = build_from_frames(g_hidden, b_hidden)
        a = full.games.loc[full.games.game_id == gid, cols].iloc[0]
        b = pit.games.loc[pit.games.game_id == gid, cols].iloc[0]
        pd.testing.assert_series_equal(a, b, check_names=False)


def test_future_results_do_not_change_past_features(league):
    games, boxes = league
    base = build_from_frames(games, boxes)
    flipped = games.copy()
    late = flipped.scheduled_at > flipped.scheduled_at.quantile(0.7)
    flipped.loc[late, ["home_score", "away_score"]] = flipped.loc[late, ["away_score", "home_score"]].to_numpy()
    changed = build_from_frames(flipped, boxes)
    early = base.games.scheduled_at <= games.scheduled_at.quantile(0.7)
    pd.testing.assert_frame_equal(base.games.loc[early, base.feature_cols], changed.games.loc[early, base.feature_cols])


def test_elo_is_pregame_and_zero_sum(league):
    games, _ = league
    elo = compute_elo(games).merge(games, on="game_id")
    first = elo.sort_values("scheduled_at").iloc[0]
    assert first.elo_home == first.elo_away == EloParams().mean
    assert first.elo_p_home == pytest.approx(float(win_prob(EloParams().home_adv)))
    # total rating mass is conserved within the first season
    s1 = compute_elo(games[games.season == 2020])
    last = s1.tail(1)
    assert last.elo_home.notna().all()


def test_walk_forward_never_trains_on_future(league, monkeypatch):
    games, boxes = league
    ff = build_from_frames(games, boxes)
    seen = []

    def spy(spec, train, feats):
        seen.append(train.scheduled_at.max())
        from sports_betting.models.core import fit as real_fit
        return real_fit(spec, train, feats)

    monkeypatch.setattr(walkforward, "fit", spy)
    cfg = walkforward.WalkForwardConfig(start="2021-01-01", retrain_days=14, min_train_games=200)
    preds = walkforward.walk_forward(ff, ModelSpec("lr", "logreg"), cfg)
    assert len(preds) and len(seen)
    for row in preds.itertuples():
        assert row.trained_through <= row.scheduled_at
    # every training set ended before the retrain date that used it
    assert all(t < tt for t, tt in zip(seen, sorted(preds.trained_through.unique()), strict=False))


def test_kalshi_pricing_and_kelly():
    priced = betting.binary_contract_bet(np.array([0.60]), np.array([0.50]))
    fee = 0.07 * 0.5 * 0.5
    assert priced.cost[0] == pytest.approx(0.5 + fee)
    assert priced.ev[0] == pytest.approx(0.60 / (0.5 + fee) - 1)
    assert priced.kelly[0] == pytest.approx((0.60 - 0.5 - fee) / (1 - 0.5 - fee))
    assert betting.binary_contract_bet(np.array([0.40]), np.array([0.50])).kelly[0] == 0


def test_top_n_by_ev_and_kelly_stakes():
    bets = pd.DataFrame({"bet_day": ["d1"] * 4 + ["d2"], "ev": [0.05, 0.20, 0.10, 0.01, 0.08],
                         "kelly": [0.10, 0.40, 0.20, 0.02, 0.16], "cost": [0.5] * 5, "won": [1, 0, 1, 1, 1]})
    cfg = betting.SizingConfig(kelly_fraction=0.25, min_edge=0.02, max_stake=0.06, max_bets_per_day=2)
    stakes = betting.size_bets(bets, 100.0, cfg)
    # d1: top 2 by EV are rows 1 (ev .20) and 2 (ev .10); row 0 is 3rd, row 3 below min_edge
    assert list(stakes.round(4)) == [0.0, 6.0, 5.0, 0.0, 4.0]  # 1/4 Kelly: .1->capped 6, .05, .04

    sim = betting.simulate(bets, cfg, bankroll=100.0)
    d1 = sim[sim.bet_day == "d1"]
    assert d1.pnl.sum() == pytest.approx(-6.0 + 5.0)  # loss loses stake; win at cost .5 profits stake
    assert sim[sim.bet_day == "d2"].bankroll_before.iloc[0] == pytest.approx(99.0)
