import json
import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from sports_betting.backtest import betting
from sports_betting.backtest.walkforward import WalkForwardConfig, calibration_table, score, walk_forward
from sports_betting.common.config import get_settings
from sports_betting.common.timeutil import utcnow
from sports_betting.db.session import get_engine
from sports_betting.features.build import build_features
from sports_betting.models.core import DEFAULT_SPECS

log = logging.getLogger(__name__)


def run_backtest(models: list[str], wf: WalkForwardConfig, sizing: betting.SizingConfig,
                 kalshi_minutes_before_tip: int = 60) -> Path:
    engine = get_engine()
    ff = build_features(engine)
    out_dir = get_settings().raw_dir.parent / "backtests" / utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(
        {"models": models, "walk_forward": asdict(wf), "sizing": asdict(sizing),
         "kalshi_minutes_before_tip": kalshi_minutes_before_tip}, indent=2, default=str))

    summaries = {}
    for name in models:
        preds = walk_forward(ff, DEFAULT_SPECS[name], wf)
        if preds.empty:
            log.warning("%s: no predictions", name)
            continue
        if name == "market":
            preds = preds.dropna(subset=["market_p_home"])
        preds.to_csv(out_dir / f"preds_{name}.csv", index=False)
        by_season = score(preds)
        by_season.to_csv(out_dir / f"score_{name}.csv")
        calibration_table(preds).to_csv(out_dir / f"calibration_{name}.csv")
        overall = score(preds, by=None).iloc[0]

        bets = {}
        for label, cands in (("pinnacle", betting.sportsbook_candidates(preds, engine)),
                             ("kalshi", betting.kalshi_candidates(preds, engine, kalshi_minutes_before_tip))):
            if cands.empty:
                continue
            sim = betting.simulate(cands, sizing)
            sim.to_csv(out_dir / f"bets_{name}_{label}.csv", index=False)
            bets[label] = betting.summarize(sim)
        summaries[name] = {"overall": overall.to_dict(), **{f"bets_{k}": v.to_dict() for k, v in bets.items()}}
        print(f"\n=== {name} ===\n{by_season.round(4).to_string()}")
        for k, v in bets.items():
            print(f"-- betting at {k} prices --\n{v.round(4).to_string()}")

    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, default=float))
    _append_trials(out_dir, summaries, wf, sizing, kalshi_minutes_before_tip)
    table = pd.DataFrame({k: v["overall"] for k, v in summaries.items()}).T
    print(f"\n=== overall ===\n{table.round(4).to_string()}\n\nreport: {out_dir}")
    return out_dir


def _append_trials(out_dir: Path, summaries: dict, wf: WalkForwardConfig, sizing: betting.SizingConfig,
                   minutes_before_tip: int) -> None:
    """Every model x price-source result is a trial. The ledger is the denominator for overfitting checks
    (probability of backtest overfitting, deflated Sharpe): we never report a best result without it."""
    ledger = out_dir.parent / "trials.csv"
    rows = []
    for model, res in summaries.items():
        base = {"run": out_dir.name, "model": model, "walk_forward": json.dumps(asdict(wf)),
                "sizing": json.dumps(asdict(sizing)), "minutes_before_tip": minutes_before_tip,
                **{f"pred_{k}": v for k, v in res["overall"].items()}}
        venues = [k for k in res if k.startswith("bets_")] or [None]
        for v in venues:
            rows.append({**base, "price_source": v.removeprefix("bets_") if v else None,
                         **({f"bet_{k}": x for k, x in res[v].items()} if v else {})})
    pd.DataFrame(rows).to_csv(ledger, mode="a", header=not ledger.exists(), index=False)
