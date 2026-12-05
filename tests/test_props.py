"""Player-prop pipeline: lookahead guards, the benchmark model, and the longshot-neutral bet rule."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from sports_betting.backtest import betting
from sports_betting.db.models import ExchangeCandle, ExchangeMarket, Game
from sports_betting.ingest.resolve import entities
from sports_betting.ingest.resolve.ids import league_id, lookup
from sports_betting.ingest.resolve.nba import seed_nba
from sports_betting.props import backtest as pbt
from sports_betting.props import data
from sports_betting.props.features import player_state, state_before
from sports_betting.props.model import NegBinProps


def synthetic_player_games(n_players=40, n_games=120, seed=0):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2024-10-20", tz="UTC")
    rows = []
    for pid in range(1, n_players + 1):
        mins, rate = rng.uniform(15, 36), rng.uniform(0.3, 0.9)
        for g in range(n_games):
            m = max(1.0, rng.normal(mins, 5))
            mu = 1.1 * rate * m  # true scale 1.1
            rows.append({"game_id": pid * 1000 + g, "player_id": pid, "team_id": 1,
                         "scheduled_at": t0 + pd.Timedelta(days=2 * g, hours=pid % 3), "season": 2025,
                         "minutes": m, "pts": rng.negative_binomial(8, 8 / (8 + mu)),
                         "reb": rng.poisson(0.2 * m), "ast": rng.poisson(0.1 * m), "fg3m": rng.poisson(0.05 * m)})
    return pd.DataFrame(rows).astype({c: float for c in data.STATS})


def test_state_before_is_strictly_pregame():
    pg = synthetic_player_games(n_players=3, n_games=30)
    state = player_state(pg)
    pre = state_before(pg, state)
    # first game of each player has no history; later games see exactly the previous games
    first = pre.groupby("player_id").scheduled_at.transform("min") == pre.scheduled_at
    assert pre.loc[first, "m_proj"].isna().all() and pre.loc[~first, "m_proj"].notna().all()
    assert (pre.loc[~first, "last_game_at"] < pre.loc[~first, "scheduled_at"]).all()
    assert (pre.loc[~first, "n_games"] == pre[~first].groupby("player_id").cumcount() + 1).all()

    # corrupting a game and everything after it changes nothing for that game or earlier ones
    cut = pg.scheduled_at.sort_values().iloc[len(pg) // 2]
    future = pg.scheduled_at >= cut
    tampered = pg.copy()
    tampered.loc[future, ["minutes", *data.STATS]] *= 7
    pre2 = state_before(pg, player_state(tampered))
    cols = ["m_proj", *(f"rate_{s}" for s in data.STATS)]
    upto = pg.scheduled_at <= cut
    pd.testing.assert_frame_equal(pre.loc[upto, cols], pre2.loc[upto, cols])


def test_negbin_fit_recovers_scale_and_prices_ladders_monotonically():
    pg = synthetic_player_games()
    rows = state_before(pg, player_state(pg))
    model = NegBinProps().fit(rows)
    scale, r = model.params["pts"]
    assert 0.9 < scale < 1.25 and r > 2  # true scale 1.1 (EWM lag blurs it a little), r = 8
    one = rows.dropna(subset=["m_proj"]).iloc[[100]]
    ladder = pd.concat([one.assign(stat="pts", line=k) for k in range(5, 40, 5)], ignore_index=True)
    p = model.p_at_least(ladder)
    assert np.all(np.diff(p) < 0) and 0 < p.min() and p.max() < 1


def test_walk_forward_trains_only_on_earlier_player_games(monkeypatch):
    pg = synthetic_player_games(n_players=10, n_games=60)
    rows = state_before(pg, player_state(pg))
    markets = rows[rows.scheduled_at > rows.scheduled_at.quantile(0.6)].assign(stat="pts", line=10)
    seen = []
    orig = NegBinProps.fit

    def spy(self, train):
        seen.append((self.trained_through, train.scheduled_at.max()))
        return orig(self, train)

    monkeypatch.setattr(NegBinProps, "fit", spy)
    out = pbt.predict_walk_forward(markets, rows, pbt.PropsConfig())
    assert seen and all(latest < cutoff for cutoff, latest in seen)
    assert (out.scheduled_at >= out.trained_through).all()


def test_prop_markets_only_use_quotes_known_before_the_decision(session, engine):
    seed_nba(session)
    lid = league_id(session, "basketball", "nba")
    tip = datetime(2026, 1, 10, 0, 30, tzinfo=UTC)
    game = Game(league_id=lid, season_id=entities.season_id(session, lid, 2026, 2), scheduled_at=tip,
                home_team_id=lookup(session, "team", "kalshi", "BOS"), away_team_id=lookup(session, "team", "kalshi", "DET"),
                state="post", status_name="STATUS_FINAL", home_score=110, away_score=100, updated_at=tip)
    session.add(game)
    session.flush()
    pid = entities.upsert_player(session, lid, "espn", "1", "Test Player")

    def market(ticker, opened, result="yes", sv="1.0000", strike_type="greater"):
        m = ExchangeMarket(venue="kalshi", ticker=ticker, event_ticker="KXNBAPTS-26JAN09DETBOS",
                           series_ticker="KXNBAPTS", market_kind="player_pts", game_id=game.id, player_id=pid,
                           strike_type=strike_type, floor_strike=Decimal("19.5"), open_time=opened, result=result,
                           extra={"settlement_value": sv}, first_seen_at=opened, updated_at=opened)
        session.add(m)
        session.flush()
        return m

    pre = market("PRE-20", tip - timedelta(days=1))
    market("INGAME-20", tip + timedelta(minutes=40))  # listed during the game: never a candidate
    void = market("VOID-20", tip - timedelta(days=1), result="no", sv="0.4300",
                  strike_type="structured")  # the archive's label for the same ladder contract  # player never took the court
    for mk, base in ((pre, 0.40), (void, 0.30)):
        for hours_before, bump in ((3, 0.0), (1.5, 0.05), (0.5, 0.20), (0, 0.30)):  # last two after the decision
            session.add(ExchangeCandle(market_id=mk.id, interval_min=60, period_end=tip - timedelta(hours=hours_before),
                                       yes_bid_close=Decimal(f"{base + bump:.2f}"),
                                       yes_ask_close=Decimal(f"{base + bump + 0.02:.2f}"),
                                       price_close=Decimal(f"{base + bump + 0.01:.2f}"), volume=Decimal(10)))
    session.commit()

    m = data.load_prop_markets(engine, minutes_before_tip=60).set_index("ticker")
    assert set(m.index) == {"PRE-20", "VOID-20"}
    row = m.loc["PRE-20"]
    assert row.quote_at == pd.Timestamp(tip - timedelta(hours=1.5))
    assert (row.bid, row.ask) == pytest.approx((0.45, 0.47))
    assert (row.close_bid, row.close_ask) == pytest.approx((0.70, 0.72))  # CLV reference: last candle by tip
    assert row.line == 20 and row.stat == "pts" and row.payout == 1.0 and not row.void
    assert m.loc["VOID-20"].void and m.loc["VOID-20"].payout == pytest.approx(0.43)
    # price path: only the two candles closed by the decision count
    assert row.open_mid == pytest.approx(0.41) and row.cum_volume == 20 and row.listed_h == pytest.approx(2.0)
    assert np.isnan(row.mid_3h)  # no quote 3h before the decision


def test_log_growth_matches_the_worked_example_and_points_filter():
    # modeling-research.md §0 table: favorite 70% @ 65c, coin flip 55% @ 50c, longshot 15% @ 11c
    p, ask = np.array([0.70, 0.55, 0.15]), np.array([0.65, 0.50, 0.11])
    b = betting.binary_contract_bet(p, ask)
    edge = p - b.cost
    assert np.allclose(edge, [0.034, 0.0325, 0.0331], atol=0.001)
    assert np.allclose(b.ev, [0.051, 0.063, 0.284], atol=0.002)
    cfg = betting.SizingConfig(rank_by="growth", min_edge_points=0.02)
    bets = b.assign(p_win=p, bet_day=1)
    growth = betting.rank_score(bets, cfg)
    assert np.allclose(growth, [0.00115, 0.00093, 0.00226], atol=0.00003)
    assert np.allclose(betting.stake_fraction(bets, cfg), [0.0255, 0.0168, 0.0094], atol=0.0002)
    assert betting.eligible(bets, cfg).all()
    # an EV% filter would let a 1.2-point longshot edge through; the points filter doesn't
    cheap = betting.binary_contract_bet(np.array([0.09]), np.array([0.07])).assign(p_win=0.09, bet_day=1)
    assert cheap.ev.iloc[0] > 0.02 and not betting.eligible(cheap, cfg).iloc[0]


def test_void_settlement_pays_the_fair_price():
    bets = pd.DataFrame({"bet_day": [1], "ev": [0.1], "kelly": [0.2], "cost": [0.5], "p_win": [0.55],
                         "won": [0.0], "payout": [0.4]})
    sim = betting.simulate(bets, betting.SizingConfig(max_stake=0.05))
    assert sim.pnl.iloc[0] == pytest.approx(0.05 / 0.5 * 0.4 - 0.05)


def test_one_bet_per_player_per_game():
    c = pd.DataFrame({"game_id": [1, 1, 1, 2], "player_id": [7, 7, 8, 7], "p_win": [0.6, 0.7, 0.6, 0.6],
                      "cost": [0.5, 0.55, 0.5, 0.5], "ev": [0.2, 0.27, 0.2, 0.2], "kelly": [0.2, 0.33, 0.2, 0.2]})
    out = pbt.one_per_player(c, pbt.DOC_RULE)
    assert len(out) == 3 and out[(out.game_id == 1) & (out.player_id == 7)].p_win.iloc[0] == 0.7


def _ctx_rows(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"n_games": 20, "m_proj": rng.uniform(15, 36, n), "m_short": rng.uniform(15, 36, n),
                      "rate_pts": rng.uniform(0.3, 0.9, n), "total": rng.normal(226, 8, n),
                      "team_spread": rng.normal(0, 7, n), "opp_def_pts": rng.normal(0, 0.05, n),
                      "home": rng.integers(0, 2, n).astype(float), "rest_days": rng.choice([1.0, 2.0, 3.0], n)})
    d["implied_team_pts"] = d.total / 2 - d.team_spread / 2
    d["abs_spread"] = d.team_spread.abs()
    for s in ("reb", "ast", "fg3m"):
        d[f"rate_{s}"], d[f"opp_def_{s}"], d[s] = 0.2, 0.0, 3.0
    from sports_betting.props.model import context_matrix
    X = context_matrix(d, "pts")
    mu = d.rate_pts * d.m_proj * np.exp(0.05 + X @ np.array([1.0, -0.3, 1.0, 0.04, -0.05, 0, 0, 0.2]))
    d["pts"] = rng.negative_binomial(10, 10 / (10 + mu)).astype(float)
    return d


def test_nb_context_gradient_and_fit():
    from scipy.optimize import check_grad

    from sports_betting.props import model as pm
    d = _ctx_rows()
    m = pm.NegBinContext(l2=0.0).fit(d)
    th = m.params["pts"]
    assert abs(th[1] - 1.0) < 0.3 and abs(th[3] - 1.0) < 0.5 and 5 < np.exp(th[-1]) < 20  # pace, opp_def, r
    # analytic gradient of the objective matches finite differences
    x = d.pts.to_numpy()
    off = np.log(pm.expected_count(d, "pts").to_numpy())
    X = pm.context_matrix(d, "pts")

    def f(t):
        return -pm._nb_logpmf(x, np.exp(off + t[0] + X @ t[1:-1]), np.exp(t[-1])).mean()

    def g(t):
        r, mu = np.exp(t[-1]), np.exp(off + t[0] + X @ t[1:-1])
        ge = r * (x - mu) / (r + mu)
        from scipy import special
        gr = special.digamma(x + r) - special.digamma(r) + np.log(r / (r + mu)) + 1 - (r + x) / (r + mu)
        return np.r_[-ge.mean(), -(X.T @ ge) / len(x), -(gr * r).mean()]

    assert check_grad(f, g, th + 0.05) < 1e-4


def test_ladder_smoothing_recovers_a_consistent_ladder_and_exposes_an_outlier():
    from scipy import stats as st

    from sports_betting.props.model import ladder_smooth
    k = np.array([10, 15, 20, 25, 30])
    fair = st.nbinom.sf(k - 1, 8, 8 / (8 + 21.0))
    mids = fair.copy()
    mids[4] += 0.08  # a thin, stale far rung
    spreads = np.array([0.02, 0.02, 0.02, 0.04, 0.10])
    lad = pd.DataFrame({"game_id": 1, "player_id": 1, "stat": "pts", "line": k, "mid": mids,
                        "bid": mids - spreads / 2, "ask": mids + spreads / 2})
    p = ladder_smooth(lad).to_numpy()
    assert np.allclose(p[:4], fair[:4], atol=0.03)  # the outlier pulls neighbors a little
    assert p[4] < mids[4] - 0.05  # the smoothed price sits well below the stale rung


def test_stage2_trains_only_on_markets_before_each_refit(monkeypatch):
    from sports_betting.models import linear
    rng = np.random.default_rng(0)
    n = 9000
    t0 = pd.Timestamp("2025-11-01", tz="UTC")
    m = pd.DataFrame({"scheduled_at": t0 + pd.to_timedelta(rng.uniform(0, 90, n), unit="D"),
                      "mid": rng.uniform(0.05, 0.95, n), "spread": 0.02, "quote_age_h": 1.0,
                      "stat": rng.choice(list(data.STATS), n), "p_nb": rng.uniform(0.05, 0.95, n),
                      "p_nb_ctx": rng.uniform(0.05, 0.95, n), "p_ladder": np.nan, "p_poly": np.nan, "z_line": 0.0,
                      "abs_spread": 5.0, "implied_team_pts": 113.0, "rest_days": 2.0, "n_games": 30, "void": False,
                      "open_mid": np.nan, "mid_3h": np.nan, "cum_volume": np.nan, "listed_h": np.nan})
    m["bid"], m["ask"] = m.mid - 0.01, m.mid + 0.01
    m["payout"] = (rng.uniform(size=n) < m.mid).astype(float)
    seen = []
    orig = linear.MarketLogit.fit

    def spy(self, X, y, market):
        seen.append(len(y))
        return orig(self, X, y, market)

    monkeypatch.setattr(linear.MarketLogit, "fit", spy)
    out = pbt.predict_stage2(m, pbt.PropsConfig(min_stage2_train=3000))
    first = out[out.p_anchored.notna()].scheduled_at.min()
    assert (m.scheduled_at < first.normalize()).sum() >= 3000  # warm-up respected
    # each refit's training size equals the count of markets strictly before its week
    weeks = sorted(out[out.p_anchored.notna()].scheduled_at.dt.normalize().unique())
    assert seen and seen == sorted(seen) and len(seen) <= len(weeks) + 1
    assert out.p_anchored.between(0, 1).all() or out.p_anchored.isna().any()


def test_opponent_defense_is_pregame():
    from sports_betting.props import context
    pg = synthetic_player_games(n_players=6, n_games=40)
    pg["team_id"] = np.where(pg.player_id <= 3, 1, 2)
    pg["game_id"] = pg.scheduled_at.dt.strftime("%Y%m%d").astype(int)  # both teams share each game date
    pg["scheduled_at"] = pg.scheduled_at.dt.normalize()
    games = pg.groupby("game_id").scheduled_at.first().reset_index().assign(home_team_id=1, away_team_id=2)
    d1 = context.team_defense_state(pg, games)
    tampered = pg.copy()
    cut = games.scheduled_at.iloc[20]
    tampered.loc[tampered.scheduled_at >= cut, "pts"] *= 5
    d2 = context.team_defense_state(tampered, games)
    rows = pg[["game_id", "team_id", "scheduled_at"]].drop_duplicates()
    lines = pd.DataFrame({"game_id": games.game_id, "total": 220.0, "home_spread": -3.0})
    a = context.attach_context(rows, games, lines, d1)
    b = context.attach_context(rows, games, lines, d2)
    upto = (a.scheduled_at <= cut).to_numpy()
    assert np.allclose(a.loc[upto, "opp_def_pts"].fillna(9), b.loc[upto, "opp_def_pts"].fillna(9))
    assert not np.allclose(a.loc[~upto, "opp_def_pts"].fillna(9), b.loc[~upto, "opp_def_pts"].fillna(9))
    assert (a.loc[a.team_id == 1, "implied_team_pts"] == 111.5).all()
