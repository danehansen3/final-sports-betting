import argparse
import sys

from sports_betting.common.log import setup_logging


def cmd_seed(_args) -> None:
    from sports_betting.db.session import session_scope
    from sports_betting.ingest.resolve.nba import seed_nba

    with session_scope() as s:
        seed_nba(s)
    print("seeded NBA league + teams")


def cmd_daily(args) -> None:
    from sports_betting.ingest.jobs.common import build_pipeline
    from sports_betting.ingest.jobs.nba import run_daily

    run_daily(build_pipeline(), days_back=args.days_back, days_ahead=args.days_ahead)


def cmd_snapshot(args) -> None:
    from sports_betting.ingest.jobs.common import JobLocked, build_pipeline
    from sports_betting.ingest.jobs.nba import run_snapshot

    try:
        run_snapshot(build_pipeline(), force=args.force)
    except JobLocked:
        print("another snapshot is running; skipping")


def cmd_replay(args) -> None:
    from sports_betting.ingest.jobs.common import build_pipeline

    p = build_pipeline()
    n = p.replay(args.source, args.endpoint, only_failed=not args.all)
    print(f"replayed {n} fetches: {p.stats}")


def cmd_backfill(args) -> None:
    from sports_betting.ingest.jobs import backfill
    from sports_betting.ingest.jobs.common import build_pipeline, job_run

    years = range(args.from_year, args.to_year + 1)
    p = build_pipeline()
    if args.target == "espn":
        backfill.backfill_espn(p, years)
    elif args.target == "nba-stats":
        backfill.backfill_nba_stats(p, years, args.kinds)
    elif args.target == "polymarket":
        backfill.backfill_polymarket(p)
    elif args.target == "polymarket-trades":
        with job_run("backfill_polymarket_trades", p):
            backfill.fill_polymarket_prop_trades(p)
    elif args.target == "kalshi-trades":
        with job_run("backfill_kalshi_trades", p):
            backfill.fill_kalshi_prop_trades(p)
    elif args.target == "kalshi-props":
        backfill.backfill_kalshi_props(p)
    else:
        backfill.backfill_kalshi(p)
    print(p.stats)


def cmd_props_backtest(args) -> None:
    from sports_betting.props.backtest import MODELS, PropsConfig, run_props_backtest

    models = tuple(args.models.split(",")) if args.models else MODELS
    run_props_backtest(PropsConfig(val_end=args.val_end, minutes_before_tip=args.minutes_before_tip,
                                   train_seasons=args.train_seasons, max_spread=args.max_spread), models)


def cmd_props_maker(args) -> None:
    from sports_betting.props.maker import run_maker_backtest

    run_maker_backtest(tuple(int(x) for x in args.minutes.split(",")))


def cmd_qc(_args) -> None:
    from sports_betting.ingest.qc import print_qc

    print_qc()


def cmd_backtest(args) -> None:
    from sports_betting.backtest.betting import SizingConfig
    from sports_betting.backtest.run import run_backtest
    from sports_betting.backtest.walkforward import WalkForwardConfig

    wf = WalkForwardConfig(start=args.start, end=args.end, retrain_days=args.retrain_days,
                           train_seasons=args.train_seasons)
    sizing = SizingConfig(kelly_fraction=args.kelly, min_edge=args.min_edge, max_bets_per_day=args.max_bets)
    run_backtest(args.models.split(","), wf, sizing, args.minutes_before_tip)


def cmd_train(args) -> None:
    from sports_betting.db.session import get_engine
    from sports_betting.features.build import build_features
    from sports_betting.models.core import DEFAULT_SPECS
    from sports_betting.models.registry import promote, train_production

    version, path = train_production(build_features(get_engine()), DEFAULT_SPECS[args.model])
    if args.promote:
        promote(args.model, version)
    print(f"trained {args.model} {version} -> {path}")


def cmd_predict(_args) -> None:
    from sports_betting.live.predict import run_predict

    out = run_predict()
    print(out.to_string(index=False) if not out.empty else "nothing to propose")


def cmd_status(_args) -> None:
    from sports_betting.ingest.status import print_status

    print_status()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sb")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed", help="create league/team reference rows").set_defaults(fn=cmd_seed)
    d = sub.add_parser("daily", help="schedule/results, rosters, Kalshi settlement")
    d.add_argument("--days-back", type=int, default=2)
    d.add_argument("--days-ahead", type=int, default=7)
    d.set_defaults(fn=cmd_daily)
    sn = sub.add_parser("snapshot", help="injuries, odds, props, Kalshi quotes (self-paced)")
    sn.add_argument("--force", action="store_true", help="run even if not due")
    sn.set_defaults(fn=cmd_snapshot)
    r = sub.add_parser("replay", help="re-parse archived raw responses without network")
    r.add_argument("--source", required=True)
    r.add_argument("--endpoint", required=True)
    r.add_argument("--all", action="store_true", help="replay all, not just pending/failed")
    r.set_defaults(fn=cmd_replay)
    b = sub.add_parser("backfill", help="historical backfill (resumable)")
    b.add_argument("target", choices=["espn", "nba-stats", "kalshi", "kalshi-props", "polymarket", "polymarket-trades", "kalshi-trades"])
    b.add_argument("--from", dest="from_year", type=int, default=2009, help="ESPN season year (2009 = 2008-09)")
    b.add_argument("--to", dest="to_year", type=int, default=2027)
    b.add_argument("--kinds", default="TP", help="nba-stats: T=team logs, P=player logs")
    b.set_defaults(fn=cmd_backfill)
    sub.add_parser("qc", help="data quality report (Phase 5)").set_defaults(fn=cmd_qc)
    bt = sub.add_parser("backtest", help="walk-forward backtest + betting simulation")
    bt.add_argument("--models", default="elo,logreg,hgb,market")
    bt.add_argument("--start", default="2011-10-01")
    bt.add_argument("--end", default=None)
    bt.add_argument("--retrain-days", type=int, default=7)
    bt.add_argument("--train-seasons", type=int, default=None)
    bt.add_argument("--kelly", type=float, default=0.25)
    bt.add_argument("--min-edge", type=float, default=0.02)
    bt.add_argument("--max-bets", type=int, default=3, help="top-N bets per day by EV")
    bt.add_argument("--minutes-before-tip", type=int, default=60)
    bt.set_defaults(fn=cmd_backtest)
    pb = sub.add_parser("props-backtest", help="walk-forward player-prop benchmark vs Kalshi ladders")
    pb.add_argument("--val-end", default="2026-07-01", help="validation before, test from this date")
    pb.add_argument("--minutes-before-tip", type=int, default=60)
    pb.add_argument("--train-seasons", type=int, default=2)
    pb.add_argument("--max-spread", type=float, default=0.10)
    pb.add_argument("--models", default=None, help="comma list; default all (nb,nb_ctx,ladder,anchored,hgb)")
    pb.set_defaults(fn=cmd_props_backtest)
    pm = sub.add_parser("props-maker", help="resting-order backtest on Kalshi prop ladders (trade tape)")
    pm.add_argument("--minutes", default="60,180", help="decision times, minutes before tip")
    pm.set_defaults(fn=cmd_props_maker)
    tr = sub.add_parser("train", help="fit a production model on all completed games")
    tr.add_argument("--model", default="hgb")
    tr.add_argument("--promote", action="store_true", help="pin this version as production")
    tr.set_defaults(fn=cmd_train)
    sub.add_parser("predict", help="score upcoming games and propose Kalshi bets").set_defaults(fn=cmd_predict)
    sub.add_parser("status", help="recent jobs and today's coverage").set_defaults(fn=cmd_status)

    args = ap.parse_args(argv)
    setup_logging(args.cmd)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
