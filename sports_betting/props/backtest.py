"""Walk-forward backtest of the prop benchmark against Kalshi prop ladders.

Periods (docs/modeling-research.md §5):
  validation  markets before VAL_END (2025-26 season): fit the shrink weight w, compare ranking rules
  test        markets from VAL_END on (2026-27 season): report only; nothing is chosen here

Bet rule (§0, longshot-neutral):
  1. p_used = p_market + w (p_model - p_market); the market is Kalshi's mid at the decision time
     (no Polymarket/Novig prop consensus yet), w fitted on validation log loss.
  2. Each side of each line is a candidate: YES at the ask, NO at 1 - bid; cost includes the Kalshi fee.
  3. Keep candidates with p_used - cost >= 2 points (not EV%), and at most one per player per game
     (a player's ladders and stats are highly correlated).
  4. Rank the day by expected log growth at the stake we'd place; top 3; 1/4 Kelly capped at 3%.
  5. Report by price bucket so longshots that only look good can't hide in an average.
"""

import json
import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from sports_betting.backtest import betting
from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import utcnow
from sports_betting.db.session import get_engine
from sports_betting.props import data
from sports_betting.props.features import player_state, state_before
from sports_betting.props.model import NegBinProps

log = logging.getLogger(__name__)

PRICE_BUCKETS = [0, 0.10, 0.20, 0.35, 0.65, 0.80, 0.90, 1.0]


@dataclass(frozen=True)
class PropsConfig:
    val_end: str = "2026-07-01"
    minutes_before_tip: int = 60
    retrain_days: int = 7
    train_seasons: int = 2  # seasons of player-games before the current one used to fit the model
    max_spread: float = 0.10  # wider quotes are too stale/thin to treat the mid as a price
    shrink_grid: tuple[float, ...] = tuple(np.round(np.arange(0, 1.01, 0.05), 2))


DOC_RULE = betting.SizingConfig(rank_by="growth", min_edge_points=0.02)
VARIANTS = {
    "growth_points": DOC_RULE,  # the rule in modeling-research.md §0
    "ev_points": replace(DOC_RULE, rank_by="ev"),
    "edge_points": replace(DOC_RULE, rank_by="edge"),
    "ev_evpct": betting.SizingConfig(rank_by="ev"),  # the naive EV% rule, for comparison
}


def predict_walk_forward(markets: pd.DataFrame, train_rows: pd.DataFrame, cfg: PropsConfig) -> pd.DataFrame:
    """Refit weekly on player-games strictly before each retrain date; predict that week's markets."""
    out = []
    t = markets.scheduled_at.min().normalize()
    end = markets.scheduled_at.max() + pd.Timedelta(seconds=1)
    while t < end:
        t_next = t + pd.Timedelta(days=cfg.retrain_days)
        week = markets[(markets.scheduled_at >= t) & (markets.scheduled_at < t_next)]
        if not week.empty:
            season = week.season.min()
            train = train_rows[(train_rows.scheduled_at < t) & (train_rows.season >= season - cfg.train_seasons)]
            model = NegBinProps(trained_through=t).fit(train)
            out.append(week.assign(p_model=model.p_at_least(week), trained_through=t,
                                   **{f"param_{s}": [model.params[s]] * len(week) for s in data.STATS}))
        t = t_next
    return pd.concat(out, ignore_index=True)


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


def bucket_report(sim: pd.DataFrame) -> pd.DataFrame:
    if sim.empty:
        return pd.DataFrame()
    return sim.groupby("price_bucket", observed=True).agg(
        bets=("pnl", "size"), staked=("stake", "sum"), pnl=("pnl", "sum"), win_rate=("won", "mean"),
        mean_p=("p_win", "mean"), mean_price=("price", "mean"), avg_clv=("clv", "mean")).assign(
        roi=lambda d: d.pnl / d.staked)


def run_props_backtest(cfg: PropsConfig | None = None) -> Path:
    cfg = cfg or PropsConfig()
    engine = get_engine()
    out_dir = get_settings().raw_dir.parent / "backtests" / f"{utcnow():%Y%m%dT%H%M%SZ}_props"
    out_dir.mkdir(parents=True, exist_ok=True)

    pg = data.load_player_games(engine)
    state = player_state(pg)
    train_rows = state_before(pg, state)  # each player-game with the state from before it
    markets = data.load_prop_markets(engine, cfg.minutes_before_tip)
    markets = state_before(markets, state)
    n_all = len(markets)
    markets = markets[markets.m_proj.notna() & markets.payout.notna()]
    log.info("prop markets: %d with a pre-decision quote, %d with player history and a settlement",
             n_all, len(markets))

    preds = predict_walk_forward(markets, train_rows, cfg)
    preds["p_model"] = preds.p_model.clip(0.005, 0.995)
    preds["split"] = np.where(preds.scheduled_at < pd.Timestamp(cfg.val_end, tz="UTC"), "validation", "test")
    preds["spread"] = preds.ask - preds.bid
    preds["mid_bucket"] = pd.cut(preds.mid, PRICE_BUCKETS)
    preds.to_csv(out_dir / "preds.csv", index=False)

    # Scoring: settled (not voided) markets with a usable two-sided quote.
    scored = preds[~preds.void & (preds.bid > 0) & (preds.ask < 1) & (preds.spread <= cfg.max_spread)].assign(
        y=lambda d: d.payout)
    val = scored[scored.split == "validation"]
    grid = {w: log_loss(val.y, val.mid + w * (val.p_model - val.mid), labels=[0, 1]) for w in cfg.shrink_grid}
    w = min(grid, key=grid.get) if len(val) else 0.5
    preds["p_used"] = (preds.mid + w * (preds.p_model - preds.mid)).clip(0.001, 0.999)
    scored = scored.assign(p_used=lambda d: (d.mid + w * (d.p_model - d.mid)).clip(0.001, 0.999))

    report: dict = {"config": asdict(cfg), "shrink_w": w, "shrink_grid_ll": grid,
                    "markets_with_quote": n_all, "markets_scored": len(scored)}
    for split, d in scored.groupby("split"):
        st = pd.concat([score_table(d, "p_model").assign(p="model"), score_table(d, "p_used").assign(p="shrunk")])
        by_stat = score_table(d, "p_model", by="stat")
        by_bucket = score_table(d, "p_model", by="mid_bucket")
        for name, t in (("overall", st), ("by_stat", by_stat), ("by_bucket", by_bucket)):
            t.to_csv(out_dir / f"score_{split}_{name}.csv")
        report[f"score_{split}"] = st.reset_index(drop=True).to_dict("records")
        print(f"\n=== {split}: model vs Kalshi mid ===\n{st.round(4).to_string()}\n{by_stat.round(4).to_string()}"
              f"\n-- by market price --\n{by_bucket.round(4).to_string()}")

    # Betting: on quotes within the spread cap, both splits, every variant (all logged as trials).
    quotable = preds[preds.spread <= cfg.max_spread]
    trials = []
    for split in ("validation", "test"):
        c = candidates(quotable[quotable.split == split])
        for name, sizing in VARIANTS.items():
            sim = betting.simulate(one_per_player(c, sizing), sizing)
            summ = betting.summarize(sim)
            buckets = bucket_report(sim)
            sim.to_csv(out_dir / f"bets_{split}_{name}.csv", index=False)
            buckets.to_csv(out_dir / f"buckets_{split}_{name}.csv")
            report[f"bets_{split}_{name}"] = summ.to_dict()
            trials.append({"run": out_dir.name, "split": split, "variant": name, "shrink_w": w,
                           "sizing": json.dumps(asdict(sizing)), **summ.to_dict()})
            print(f"\n-- {split} / {name} --\n{summ.round(4).to_string()}\n{buckets.round(3).to_string()}")

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2, default=str))
    ledger = out_dir.parent / "trials_props.csv"
    pd.DataFrame(trials).to_csv(ledger, mode="a", header=not ledger.exists(), index=False)
    print(f"\nshrink w = {w}  (validation log loss by w: "
          f"{ {k: round(v, 4) for k, v in grid.items() if k in (0.0, 0.25, 0.5, 0.75, 1.0)} })\nreport: {out_dir}")
    return out_dir
