"""Walk-forward backtest of prop models against Kalshi prop ladders, with every result logged as a trial.

Periods (docs/modeling-research.md §5):
  validation  markets before `val_end`: fit each model's shrink weight, compare models and allocation rules
  test        markets from `val_end` on: report only; nothing is chosen here

Models (all probabilities for "player records k+ of stat"):
  nb        benchmark: negative binomial from the player's EWM per-minute rate x EWM minutes
  nb_ctx    + pace / blowout risk (DraftKings opening total and spread), opponent defense, home, rest,
            minutes trend; a negative-binomial regression refit weekly on player-games
  ladder    market only: one smooth distribution fitted to the player's whole Kalshi ladder; finds rungs
            priced off their own ladder (stale or thin books)
  poly      consensus: Polymarket's price for the identical contract (same player, stat and line), when it
            traded within 3 hours of the decision time
  anchored  logit(p) = logit(mid) + learned corrections from the disagreements above and market features
  hgb       gradient-boosted classifier on the same features plus the market price
Stage-2 models (anchored, hgb) train only on markets settled before each weekly refit, using stage-1
predictions that were themselves out-of-sample, so there's no leakage through stacking.

Bet rule (§0, longshot-neutral): p_used = mid + w (p_model - mid) with w fitted on validation; YES at the
ask, NO at 1 - bid, Kalshi fee included; edge >= 2 points; one bet per player per game; then an allocation
variant (ranking, count, price band) sizes the day at 1/4 Kelly capped at 3%.
"""

import hashlib
import json
import logging
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from sports_betting.backtest import betting
from sports_betting.common.config import ROOT, get_settings
from sports_betting.common.timeutil import utcnow
from sports_betting.db.session import get_engine
from sports_betting.models.linear import MarketLogit
from sports_betting.props import context, data
from sports_betting.props.features import player_state, state_before
from sports_betting.props.model import NegBinContext, NegBinProps, ladder_smooth

log = logging.getLogger(__name__)

PRICE_BUCKETS = [0, 0.10, 0.20, 0.35, 0.65, 0.80, 0.90, 1.0]
MODELS = ("nb", "nb_ctx", "ladder", "poly", "anchored", "hgb")


@dataclass(frozen=True)
class PropsConfig:
    val_end: str = "2026-07-01"
    minutes_before_tip: int = 60
    retrain_days: int = 7
    train_seasons: int = 2  # seasons of player-games before the current one used to fit stage 1
    max_spread: float = 0.10  # wider quotes are too stale/thin to treat the mid as a price
    min_stage2_train: int = 3000  # settled markets needed before anchored/hgb predict
    anchored_l2: float = 10.0
    shrink_grid: tuple[float, ...] = tuple(np.round(np.arange(0, 1.01, 0.05), 2))


@dataclass(frozen=True)
class Allocation:
    sizing: betting.SizingConfig
    price_band: tuple[float, float] = (0.0, 1.0)  # contract price (ask) range allowed


DOC_RULE = betting.SizingConfig(rank_by="growth", min_edge_points=0.02)
VARIANTS = {
    "growth_top3": Allocation(DOC_RULE),  # the rule in modeling-research.md §0
    "growth_top10": Allocation(replace(DOC_RULE, max_bets_per_day=10, max_daily_exposure=0.20)),
    "growth_top3_band": Allocation(DOC_RULE, (0.20, 0.85)),
    "edge_top3": Allocation(replace(DOC_RULE, rank_by="edge")),
    "ev_top3_evpct": Allocation(betting.SizingConfig(rank_by="ev")),  # naive EV% rule, for comparison
}


# --- data ------------------------------------------------------------------------------------------

def build_dataset(engine, cfg: PropsConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(player-game training rows, markets), each with pre-game player state and game context."""
    pg = data.load_player_games(engine)
    games = context.load_games(engine)
    lines = context.load_open_lines(engine)
    defense = context.team_defense_state(pg, games)
    state = player_state(pg)

    train_rows = context.attach_context(state_before(pg, state), games, lines, defense)
    markets = state_before(data.load_prop_markets(engine, cfg.minutes_before_tip), state)
    markets["team_id"] = markets.team_id.fillna(markets.last_team_id)
    markets = markets[markets.m_proj.notna() & markets.payout.notna() & markets.team_id.notna()]
    markets = context.attach_context(markets.astype({"team_id": "int64"}), games, lines, defense)
    markets["spread"] = markets.ask - markets.bid
    decision = markets.scheduled_at - pd.Timedelta(minutes=cfg.minutes_before_tip)
    markets["quote_age_h"] = (decision - markets.quote_at).dt.total_seconds() / 3600
    markets = markets.merge(data.load_poly_prop_prices(engine, cfg.minutes_before_tip),
                            on=["game_id", "player_id", "market_kind", "line"], how="left")
    return train_rows, markets.rename(columns={"poly_p": "p_poly"}).reset_index(drop=True)


# --- stage 1: player-game models, weekly walk-forward ---------------------------------------------

def _weeks(markets: pd.DataFrame, days: int):
    t = markets.scheduled_at.min().normalize()
    end = markets.scheduled_at.max() + pd.Timedelta(seconds=1)
    while t < end:
        yield t, t + pd.Timedelta(days=days)
        t += pd.Timedelta(days=days)


def predict_walk_forward(markets: pd.DataFrame, train_rows: pd.DataFrame, cfg: PropsConfig) -> pd.DataFrame:
    """Refit weekly on player-games strictly before each retrain date; predict that week's markets."""
    out = []
    warm = None
    for t, t_next in _weeks(markets, cfg.retrain_days):
        week = markets[(markets.scheduled_at >= t) & (markets.scheduled_at < t_next)]
        if week.empty:
            continue
        train = train_rows[(train_rows.scheduled_at < t) & (train_rows.season >= week.season.min() - cfg.train_seasons)]
        nb = NegBinProps(trained_through=t).fit(train)
        cols = {"p_nb": nb.p_at_least(week), "trained_through": t}
        if "implied_team_pts" in train:
            warm = NegBinContext(trained_through=t).fit(train, warm)
            cols["p_nb_ctx"] = warm.p_at_least(week)
            mu, var = np.full(len(week), np.nan), np.full(len(week), np.nan)
            for s, idx in week.groupby("stat").indices.items():
                mu[idx], var[idx] = warm.mean_var(week.iloc[idx], s)
            cols["z_line"] = (week.line.to_numpy() - 0.5 - mu) / np.sqrt(var)
        out.append(week.assign(**cols))
    return pd.concat(out, ignore_index=True)


# --- stage 2: market-trained models ----------------------------------------------------------------

def _lg(p) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=float), 0.005, 0.995))


def stage2_features(m: pd.DataFrame) -> pd.DataFrame:
    lm = _lg(m.mid)
    f = pd.DataFrame({
        "d_nb": _lg(m.p_nb) - lm,
        "d_ctx": _lg(m.p_nb_ctx) - lm,
        "d_ladder": (pd.Series(_lg(m.p_ladder), index=m.index) - lm).where(m.p_ladder.notna(), 0.0),
        "has_ladder": m.p_ladder.notna().astype(float),
        "d_poly": (pd.Series(_lg(m.p_poly), index=m.index) - lm).where(m.p_poly.notna(), 0.0),
        "has_poly": m.p_poly.notna().astype(float),
        "z_line": m.z_line,
        # price path to the decision quote (has the market been absorbing news?)
        "move_open": pd.Series(lm - _lg(m.open_mid), index=m.index).where(m.open_mid.notna(), 0.0),
        "move_3h": pd.Series(lm - _lg(m.mid_3h), index=m.index).where(m.mid_3h.notna(), 0.0),
        "has_3h": m.mid_3h.notna().astype(float),
        "log_volume": np.log1p(m.cum_volume.fillna(0.0)),
        "listed_h": m.listed_h.fillna(0.0).clip(upper=48),
        "spread": m.spread,
        "quote_age_h": m.quote_age_h.clip(upper=48),
        "abs_spread": m.abs_spread,
        "implied_team_pts": m.implied_team_pts,
        "rest_days": m.rest_days.clip(upper=7),
        "n_games": np.log1p(m.n_games),
        **{f"stat_{s}": (m.stat == s).astype(float) for s in data.STATS},
    }, index=m.index)
    return f


def predict_stage2(m: pd.DataFrame, cfg: PropsConfig) -> pd.DataFrame:
    """anchored + hgb, refit weekly on markets that settled (tipped) before the refit date."""
    m = m.copy()
    m["p_anchored"] = np.nan
    m["p_hgb"] = np.nan
    feats = stage2_features(m)
    usable = ~m.void & (m.bid > 0) & (m.ask < 1)
    for t, t_next in _weeks(m, cfg.retrain_days):
        tr = usable & (m.scheduled_at < t)
        wk = (m.scheduled_at >= t) & (m.scheduled_at < t_next)
        if tr.sum() < cfg.min_stage2_train or not wk.any():
            continue
        X, y, mid = feats[tr].to_numpy(), m.loc[tr, "payout"].to_numpy(), m.loc[tr, "mid"].to_numpy()
        anch = MarketLogit(anchored=True, l2=cfg.anchored_l2).fit(X, y, mid)
        m.loc[wk, "p_anchored"] = anch.predict(feats[wk].to_numpy(), m.loc[wk, "mid"].to_numpy())
        Xh = np.column_stack([X, _lg(mid)])
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=200, l2_regularization=1.0, random_state=0)
        hgb.fit(Xh, y.astype(int))
        m.loc[wk, "p_hgb"] = hgb.predict_proba(np.column_stack([feats[wk].to_numpy(), _lg(m.loc[wk, "mid"])]))[:, 1]
    return m


# --- evaluation ------------------------------------------------------------------------------------

def score_table(d: pd.DataFrame, p_col: str, by: str | None = None) -> pd.DataFrame:
    def one(x: pd.DataFrame) -> pd.Series:
        return pd.Series({"markets": len(x), "model_ll": log_loss(x.y, x[p_col], labels=[0, 1]),
                          "market_ll": log_loss(x.y, x.mid, labels=[0, 1]),
                          "mean_p": x[p_col].mean(), "mean_mid": x.mid.mean(), "hit_rate": x.y.mean()})
    if by is None:
        return one(d).to_frame("all").T
    return d.groupby(by, observed=True).apply(one, include_groups=False)


def candidates(m: pd.DataFrame, p_col: str = "p_used") -> pd.DataFrame:
    """Both sides of every quotable line, priced at the decision-time quote."""
    yes = m[(m.ask > 0) & (m.ask < 1)].assign(side="yes", p_win=lambda d: d[p_col], price=lambda d: d.ask,
                                               payout_side=lambda d: d.payout,
                                               clv=lambda d: d.close_mid - d.ask)
    no = m[(m.bid > 0) & (m.bid < 1)].assign(side="no", p_win=lambda d: 1 - d[p_col], price=lambda d: 1 - d.bid,
                                             payout_side=lambda d: 1 - d.payout,
                                             clv=lambda d: (1 - d.close_mid) - (1 - d.bid))
    c = pd.concat([yes, no], ignore_index=True)
    c = pd.concat([c, betting.binary_contract_bet(c.p_win.to_numpy(), c.price.to_numpy())], axis=1)
    c = c.drop(columns=["payout"]).rename(columns={"payout_side": "payout"})
    c["won"] = (c.payout == 1).astype(float)
    c["bet_day"] = c.scheduled_at.dt.tz_convert("America/New_York").dt.date
    c["price_bucket"] = pd.cut(c.price, PRICE_BUCKETS)
    return c


def one_per_player(c: pd.DataFrame, cfg: betting.SizingConfig) -> pd.DataFrame:
    """Keep, per player per game, the eligible candidate the rule would rank highest."""
    c = c[betting.eligible(c, cfg)]
    c = c.assign(_score=betting.rank_score(c, cfg))
    return c.sort_values("_score", ascending=False).drop_duplicates(["game_id", "player_id"]).drop(columns="_score")


def allocate(c: pd.DataFrame, a: Allocation) -> pd.DataFrame:
    lo, hi = a.price_band
    return betting.simulate(one_per_player(c[(c.price >= lo) & (c.price <= hi)], a.sizing), a.sizing)


def bucket_report(sim: pd.DataFrame) -> pd.DataFrame:
    if sim.empty:
        return pd.DataFrame()
    return sim.groupby("price_bucket", observed=True).agg(
        bets=("pnl", "size"), staked=("stake", "sum"), pnl=("pnl", "sum"), win_rate=("won", "mean"),
        mean_p=("p_win", "mean"), mean_price=("price", "mean"), avg_clv=("clv", "mean")).assign(
        roi=lambda d: d.pnl / d.staked)


def clv_ci(sim: pd.DataFrame) -> tuple[float, float]:
    if len(sim) < 2:
        return (np.nan, np.nan)
    se = sim.clv.std(ddof=1) / np.sqrt(len(sim))
    return (sim.clv.mean() - 1.96 * se, sim.clv.mean() + 1.96 * se)


def git_sha() -> str:
    try:
        def git(*a):
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()
        sha, dirty = git("rev-parse", "--short", "HEAD"), git("status", "--porcelain", "sports_betting")
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def run_props_backtest(cfg: PropsConfig | None = None, models: tuple[str, ...] = MODELS) -> Path:
    cfg = cfg or PropsConfig()
    engine = get_engine()
    run = f"{utcnow():%Y%m%dT%H%M%SZ}_props"
    out_dir = get_settings().raw_dir.parent / "backtests" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    (out_dir / "config.json").write_text(json.dumps({"props": asdict(cfg), "models": models, "git": sha,
                                                     "variants": {k: asdict(v) for k, v in VARIANTS.items()}},
                                                    indent=2, default=str))

    train_rows, markets = build_dataset(engine, cfg)
    log.info("prop markets with history and a pre-decision quote: %d", len(markets))
    preds = predict_walk_forward(markets, train_rows, cfg)
    preds["p_ladder"] = ladder_smooth(preds)
    preds = predict_stage2(preds, cfg)
    preds["split"] = np.where(preds.scheduled_at < pd.Timestamp(cfg.val_end, tz="UTC"), "validation", "test")
    preds["mid_bucket"] = pd.cut(preds.mid, PRICE_BUCKETS)
    preds.to_csv(out_dir / "preds.csv", index=False)

    # Scored set per model: settled, not voided, two-sided quote within the spread cap, and the model has a
    # prediction. Model and market log loss are always computed on the same rows; models with partial
    # coverage (poly: only contracts Polymarket also trades) are compared on their own subset.
    all_quotable = preds[preds.spread <= cfg.max_spread]
    report: dict = {"git": sha, "models": {}}
    trials = []
    for model in models:
        p = f"p_{model}"
        quotable = all_quotable.dropna(subset=[p])
        scored = quotable[~quotable.void & (quotable.bid > 0) & (quotable.ask < 1)].assign(y=lambda d: d.payout)
        val = scored[scored.split == "validation"]
        grid = {w: log_loss(val.y, (val.mid + w * (val[p] - val.mid)).clip(0.001, 0.999), labels=[0, 1])
                for w in cfg.shrink_grid} if len(val) else {}
        w = min(grid, key=grid.get) if grid else 0.0  # no validation coverage -> trust the market
        used = quotable.assign(p_used=(quotable.mid + w * (quotable[p] - quotable.mid)).clip(0.001, 0.999))
        res = {"shrink_w": w}
        for split in ("validation", "test"):
            s = scored[scored.split == split]
            s = s.assign(p_used=(s.mid + w * (s[p] - s.mid)).clip(0.001, 0.999))
            if s.empty:
                continue
            sc = score_table(s, p).iloc[0]
            sc_used = score_table(s, "p_used").iloc[0]
            score_table(s, p, by="mid_bucket").to_csv(out_dir / f"score_{model}_{split}_by_bucket.csv")
            score_table(s, p, by="stat").to_csv(out_dir / f"score_{model}_{split}_by_stat.csv")
            res[f"{split}_ll"] = {"model": sc.model_ll, "shrunk": sc_used.model_ll, "market": sc.market_ll,
                                  "markets": int(sc.markets)}
            c = candidates(used[used.split == split])
            for vname, alloc in VARIANTS.items():
                sim = allocate(c, alloc)
                summ = betting.summarize(sim)
                lo, hi = clv_ci(sim)
                sim.to_csv(out_dir / f"bets_{model}_{split}_{vname}.csv", index=False)
                bucket_report(sim).to_csv(out_dir / f"buckets_{model}_{split}_{vname}.csv")
                trials.append({
                    "run": run, "git": sha, "model": model, "split": split, "variant": vname, "shrink_w": w,
                    "model_ll": sc.model_ll, "shrunk_ll": sc_used.model_ll, "market_ll": sc.market_ll,
                    "markets": int(sc.markets), **summ.to_dict(), "clv_ci_lo": lo, "clv_ci_hi": hi,
                    "config_hash": hashlib.sha1(json.dumps([asdict(cfg), asdict(alloc)], default=str)
                                                .encode()).hexdigest()[:10]})
        report["models"][model] = res

    t = pd.DataFrame(trials)
    t.to_csv(out_dir / "trials.csv", index=False)
    ledger = out_dir.parent / "trials_props.csv"
    if ledger.exists() and list(pd.read_csv(ledger, nrows=0).columns) != list(t.columns):
        ledger = out_dir.parent / "trials_props_v2.csv"  # schema changed; keep old rows readable
    t.to_csv(ledger, mode="a", header=not ledger.exists(), index=False)
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, default=float))

    pd.set_option("display.width", 200)
    print(f"\n=== {run} (git {sha}) ===")
    for model, r in report["models"].items():
        lls = "  ".join(f"{k.removesuffix('_ll')} (n={v['markets']}): model {v['model']:.4f} shrunk {v['shrunk']:.4f} "
                        f"market {v['market']:.4f}"
                        for k, v in r.items() if k.endswith("_ll"))
        print(f"{model:9s} w={r['shrink_w']:.2f}  {lls}")
    cols = ["model", "split", "variant", "bets", "roi", "final_bankroll", "max_drawdown", "avg_clv", "clv_ci_lo",
            "clv_ci_hi", "beat_close_rate"]
    print("\n" + t.reindex(columns=cols).round(4).to_string(index=False))
    print(f"\nreport: {out_dir}")
    return out_dir
