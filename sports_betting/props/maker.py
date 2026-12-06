"""Resting-order (maker) backtest on Kalshi player-prop ladders.

Why: the Kalshi prop mid is calibrated, so taking liquidity pays the spread and the taker fee for no edge.
A maker quoting near that mid earns the spread instead. The risk is adverse selection: getting filled
mostly when the other side knows more (injury news, lineup changes).

Protocol, per market and variant:
  * at the decision time (tip - minutes_before_tip) post a YES bid and a YES offer (= a NO bid), priced
    from the last hourly candle closed by then: join the best bid/ask, or improve each by 1c when the
    spread is >= 3c;
  * skip the market if any fill between that candle and the decision printed outside our quotes (the
    book moved; posting could have crossed);
  * fills come only from trades after the decision and before tip (orders are cancelled at tip):
      through  a trade printed strictly beyond our price, so our level was cleared (conservative);
      touch    a taker hit our side at our price or better (ignores queue position: optimistic);
  * one contract per filled side; P&L = settlement - price - maker fee (0.0175 p(1-p), conservative).
Reported per season, by price bucket: fill rates, P&L per fill with a CI, and adverse selection (the
closing mid vs our fill price).
"""

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import Engine, text

from sports_betting.backtest.betting import kalshi_fee_per_contract
from sports_betting.common.config import ROOT
from sports_betting.db.session import get_engine
from sports_betting.props import data
from sports_betting.props.backtest import PRICE_BUCKETS, git_sha

MAKER_FEE_RATE = 0.0175


@dataclass(frozen=True)
class MakerConfig:
    minutes_before_tip: int = 60
    placement: str = "join"  # join | improve
    fill_rule: str = "through"  # through | touch
    max_spread: float = 0.10
    min_mid: float = 0.03
    max_mid: float = 0.97


def load_trades(engine: Engine, market_ids: list[int]) -> pd.DataFrame:
    t = pd.read_sql(text("""
        SELECT market_id, traded_at, yes_price, count, taker_side FROM snap.exchange_trade
        WHERE market_id = ANY(:ids) ORDER BY market_id, traded_at"""), engine, params={"ids": market_ids})
    t["traded_at"] = pd.to_datetime(t.traded_at, utc=True)
    t["yes_price"] = t.yes_price.astype(float)
    t["count"] = t["count"].astype(float)
    return t


def quotes(m: pd.DataFrame, cfg: MakerConfig) -> pd.DataFrame:
    """Our YES bid (q_bid) and YES offer (q_ask) per market at the decision time."""
    q = m[(m.bid > 0) & (m.ask < 1) & (m.ask > m.bid) & (m.ask - m.bid <= cfg.max_spread + 1e-9)
          & m.mid.between(cfg.min_mid, cfg.max_mid)].copy()
    q["q_bid"], q["q_ask"] = q.bid, q.ask
    if cfg.placement == "improve":
        wide = (q.ask - q.bid) >= 0.03 - 1e-9
        q.loc[wide, "q_bid"] = (q.bid + 0.01).round(2)
        q.loc[wide, "q_ask"] = (q.ask - 0.01).round(2)
    q["decision"] = q.scheduled_at - pd.Timedelta(minutes=cfg.minutes_before_tip)
    return q


def first_fill(q: pd.DataFrame, trades: pd.DataFrame, cfg: MakerConfig) -> pd.DataFrame:
    """Adds moved (book moved through us before the decision), bid_fill_at, ask_fill_at."""
    t = trades.merge(q[["market_id", "quote_at", "decision", "scheduled_at", "q_bid", "q_ask"]], on="market_id")
    gap = t[(t.traded_at > t.quote_at) & (t.traded_at <= t.decision)]
    moved = gap[(gap.yes_price < gap.q_bid - 1e-9) | (gap.yes_price > gap.q_ask + 1e-9)].market_id.unique()
    live = t[(t.traded_at > t.decision) & (t.traded_at <= t.scheduled_at)]
    if cfg.fill_rule == "through":
        hit_bid = live.yes_price < live.q_bid - 1e-9
        hit_ask = live.yes_price > live.q_ask + 1e-9
    else:  # touch: a taker sold into our bid / bought our offer at our price or better
        hit_bid = (live.taker_side == "no") & (live.yes_price <= live.q_bid + 1e-9)
        hit_ask = (live.taker_side == "yes") & (live.yes_price >= live.q_ask - 1e-9)
    out = q.copy()
    out["moved"] = out.market_id.isin(moved)
    def first(hit):
        at = live[hit].groupby("market_id").traded_at.min()
        if not len(at):
            return pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        return at.reindex(out.market_id.to_numpy()).set_axis(out.index)
    out["bid_fill_at"], out["ask_fill_at"] = first(hit_bid), first(hit_ask)
    out["post_volume"] = out.market_id.map(live.groupby("market_id")["count"].sum()).fillna(0.0)
    return out


def fills(f: pd.DataFrame) -> pd.DataFrame:
    """One row per filled side: buy YES at q_bid, or buy NO at 1 - q_ask."""
    f = f[~f.moved]
    yes = f[f.bid_fill_at.notna()].assign(side="yes", price=lambda d: d.q_bid, filled_at=lambda d: d.bid_fill_at)
    no = f[f.ask_fill_at.notna()].assign(side="no", price=lambda d: 1 - d.q_ask, filled_at=lambda d: d.ask_fill_at)
    x = pd.concat([yes, no], ignore_index=True)
    win = np.where(x.side == "yes", x.payout, 1 - x.payout)
    close = np.where(x.side == "yes", x.close_mid, 1 - x.close_mid)
    x["fee"] = kalshi_fee_per_contract(x.price.to_numpy(), MAKER_FEE_RATE)
    x["pnl"] = win - x.price - x.fee
    x["clv"] = close - x.price  # >0: the close moved our way; <0: adverse selection
    x["half_spread"] = (x.ask - x.bid) / 2
    x["both_sides"] = x.bid_fill_at.notna() & x.ask_fill_at.notna()
    x["bucket"] = pd.cut(x.price, PRICE_BUCKETS, include_lowest=True)
    return x


def _ci(s: pd.Series) -> tuple[float, float, float]:
    if len(s) < 2:
        return (s.mean() if len(s) else np.nan, np.nan, np.nan)
    se = s.std(ddof=1) / np.sqrt(len(s))
    return (s.mean(), s.mean() - 1.96 * se, s.mean() + 1.96 * se)


def summarize(f: pd.DataFrame, x: pd.DataFrame) -> dict:
    posted = f[~f.moved]
    pnl, lo, hi = _ci(x.pnl)
    # per (game, player, stat) ladder the fills are correlated; a clustered CI is the honest one
    by_ladder = x.groupby(["game_id", "player_id", "stat"]).pnl.sum()
    cl_mean, cl_lo, cl_hi = _ci(by_ladder)
    return {"markets": len(f), "moved_skipped": int(f.moved.sum()), "posted": len(posted),
            "bid_fill_rate": posted.bid_fill_at.notna().mean(), "ask_fill_rate": posted.ask_fill_at.notna().mean(),
            "fills": len(x), "both_sides_rate": x.both_sides.mean() if len(x) else np.nan,
            "pnl_per_fill": pnl, "pnl_ci_lo": lo, "pnl_ci_hi": hi,
            "ladder_pnl_mean": cl_mean, "ladder_ci_lo": cl_lo, "ladder_ci_hi": cl_hi, "ladders": len(by_ladder),
            "avg_clv": x.clv.mean(), "avg_half_spread": x.half_spread.mean(), "avg_fee": x.fee.mean(),
            "pnl_per_posted_market": x.pnl.sum() / max(len(posted), 1)}


VARIANTS = {f"{p}_{r}": (p, r) for p in ("join", "improve") for r in ("through", "touch")}


def run_maker_backtest(minutes: tuple[int, ...] = (60, 180)) -> Path:
    engine = get_engine()
    run = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_maker"
    out_dir = ROOT / "data" / "backtests" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    sha = git_sha()
    trials, buckets = [], []
    for mbt in minutes:
        m = data.load_prop_markets(engine, mbt)
        trades = load_trades(engine, m.market_id.tolist())
        for vname, (placement, rule) in VARIANTS.items():
            cfg = MakerConfig(minutes_before_tip=mbt, placement=placement, fill_rule=rule)
            f = first_fill(quotes(m, cfg), trades, cfg)
            x = fills(f)
            x.to_csv(out_dir / f"fills_{mbt}m_{vname}.csv", index=False)
            chash = hashlib.sha1(json.dumps(asdict(cfg)).encode()).hexdigest()[:10]
            for season, fs in f.groupby("season"):
                xs = x[x.season == season]
                trials.append({"run": run, "git": sha, "config_hash": chash, "minutes_before_tip": mbt,
                               "variant": vname, "season": int(season), **summarize(fs, xs)})
                b = xs.groupby("bucket", observed=True).agg(fills=("pnl", "size"), pnl=("pnl", "mean"),
                                                             clv=("clv", "mean"), half_spread=("half_spread", "mean"))
                buckets.append(b.reset_index().assign(minutes_before_tip=mbt, variant=vname, season=int(season)))
    t = pd.DataFrame(trials)
    t.to_csv(out_dir / "trials.csv", index=False)
    pd.concat(buckets).to_csv(out_dir / "buckets.csv", index=False)
    ledger = out_dir.parent / "trials_maker.csv"
    t.to_csv(ledger, mode="a", header=not ledger.exists(), index=False)
    pd.set_option("display.width", 250)
    cols = ["minutes_before_tip", "variant", "season", "posted", "bid_fill_rate", "ask_fill_rate", "fills",
            "pnl_per_fill", "pnl_ci_lo", "pnl_ci_hi", "ladder_ci_lo", "ladder_ci_hi", "avg_clv", "avg_half_spread"]
    print(f"\n=== {run} (git {sha}) ===")
    print(t[cols].round(4).to_string(index=False))
    print(f"\nreport: {out_dir}")
    return out_dir
