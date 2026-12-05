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
    from sports_betting.ingest.jobs.common import build_pipeline

    years = range(args.from_year, args.to_year + 1)
    p = build_pipeline()
    if args.target == "espn":
        backfill.backfill_espn(p, years)
    elif args.target == "nba-stats":
        backfill.backfill_nba_stats(p, years, args.kinds)
    else:
        backfill.backfill_kalshi(p)
    print(p.stats)


def cmd_qc(_args) -> None:
    from sports_betting.ingest.qc import print_qc

    print_qc()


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
    b.add_argument("target", choices=["espn", "nba-stats", "kalshi"])
    b.add_argument("--from", dest="from_year", type=int, default=2009, help="ESPN season year (2009 = 2008-09)")
    b.add_argument("--to", dest="to_year", type=int, default=2027)
    b.add_argument("--kinds", default="TP", help="nba-stats: T=team logs, P=player logs")
    b.set_defaults(fn=cmd_backfill)
    sub.add_parser("qc", help="data quality report (Phase 5)").set_defaults(fn=cmd_qc)
    sub.add_parser("status", help="recent jobs and today's coverage").set_defaults(fn=cmd_status)

    args = ap.parse_args(argv)
    setup_logging(args.cmd)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
