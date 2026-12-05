"""Load stats.nba.com league game logs as a second box-score source (source='nba_stats').

Games and players are matched to the ESPN-derived entities and linked via ref.external_id, so the two
sources can be compared row for row (Phase 5 QC)."""

from collections import defaultdict
from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from sports_betting.db.models import ExternalId, Player, PlayerBox, TeamBox
from sports_betting.db.repo import upsert
from sports_betting.ingest.pipeline import Fetched, handler
from sports_betting.ingest.resolve import entities
from sports_betting.ingest.resolve.ids import league_id, link, lookup, norm_name
from sports_betting.ingest.sources.nba_stats import parse

SOURCE = "nba_stats"


def _link_game(s: Session, lid: int, nba_game_id: str, game_day, team_ids: set[int]) -> int | None:
    gid = lookup(s, "game", SOURCE, nba_game_id)
    if gid is not None:
        return gid
    for delta in (0, -1, 1):  # NBA dates are local; tolerate a day of skew vs our ET dates
        gid = entities.find_game(s, lid, game_day + timedelta(days=delta), team_ids)
        if gid is not None:
            link(s, "game", SOURCE, nba_game_id, gid)
            return gid
    return None


@handler("nba_stats", "team_game_log")
def load_team_game_log(s: Session, f: Fetched) -> dict:
    lid = league_id(s, "basketball", "nba")
    by_game: dict[str, list[dict]] = defaultdict(list)
    for r in parse.rows(f.data):
        by_game[r["GAME_ID"]].append(r)
    out, unmatched = [], 0
    for nba_gid, team_rows in by_game.items():
        team_ids = {lookup(s, "team", SOURCE, r["TEAM_ID"]) for r in team_rows}
        gid = _link_game(s, lid, nba_gid, parse.game_date(team_rows[0]["GAME_DATE"]), team_ids) \
            if len(team_ids) == 2 and None not in team_ids else None
        if gid is None:
            unmatched += 1
            continue
        for r in team_rows:
            out.append({"game_id": gid, "team_id": lookup(s, "team", SOURCE, r["TEAM_ID"]), "source": SOURCE,
                        "is_home": parse.is_home(r["MATCHUP"]), "minutes": r["MIN"],
                        "extra": {"wl": r["WL"], "plus_minus": r["PLUS_MINUS"]},
                        "fetch_id": f.fetch_id, **parse.box(r)})
    if out:
        upsert(s, TeamBox, out, ["game_id", "team_id", "source"],
               [c for c in out[0] if c not in ("game_id", "team_id", "source")])
    return {"team_rows": len(out), "unmatched_games": unmatched}


class _PlayerMatcher:
    """nba_stats PLAYER_ID -> our player id: existing link, else the ESPN box-score roster of the same
    game+team by name, else a unique league-wide name match, else a new player."""

    def __init__(self, s: Session, lid: int):
        self.s, self.lid = s, lid
        self.links = dict(s.execute(select(ExternalId.external_key, ExternalId.entity_id).where(
            ExternalId.entity_type == "player", ExternalId.source == SOURCE)).all())
        self.rosters: dict[tuple[int, int], list[tuple[int, str]]] = {}
        self.stats = {"linked_existing": 0, "matched_game_roster": 0, "matched_league": 0, "created": 0}

    def _roster(self, gid: int, tid: int) -> list[tuple[int, str]]:
        if (gid, tid) not in self.rosters:
            self.rosters[(gid, tid)] = self.s.execute(
                select(Player.id, Player.norm_name).join(PlayerBox, PlayerBox.player_id == Player.id)
                .where(PlayerBox.game_id == gid, PlayerBox.team_id == tid, PlayerBox.source == "espn")).all()
        return self.rosters[(gid, tid)]

    def match(self, nba_pid: str, name: str, gid: int, tid: int) -> int:
        if nba_pid in self.links:
            self.stats["linked_existing"] += 1
            return self.links[nba_pid]
        n = norm_name(name)
        roster = self._roster(gid, tid)
        hits = [pid for pid, rn in roster if rn == n]
        if len(hits) != 1:  # fall back to surname + first initial ("Nene Hilario" vs "Nene", "PJ" vs "P.J.")
            first, *_, last = n.split() if " " in n else (n, n)
            hits = [pid for pid, rn in roster if rn.split()[-1] == last and rn[0] == first[0]]
        if len(hits) == 1:
            pid = hits[0]
            self.stats["matched_game_roster"] += 1
        else:
            pid = entities.match_player_by_name(self.s, self.lid, name, tid)
            if pid is not None:
                self.stats["matched_league"] += 1
            else:
                pid = entities.upsert_player(self.s, self.lid, SOURCE, nba_pid, name, team_id=tid)
                self.stats["created"] += 1
        link(self.s, "player", SOURCE, nba_pid, pid)
        self.links[nba_pid] = pid
        return pid


@handler("nba_stats", "player_game_log")
def load_player_game_log(s: Session, f: Fetched) -> dict:
    lid = league_id(s, "basketball", "nba")
    matcher = _PlayerMatcher(s, lid)
    games = dict(s.execute(select(ExternalId.external_key, ExternalId.entity_id).where(
        ExternalId.entity_type == "game", ExternalId.source == SOURCE)).all())
    out: dict[tuple[int, int], dict] = {}
    unmatched_game = 0
    for r in parse.rows(f.data):
        gid = games.get(r["GAME_ID"])
        tid = lookup(s, "team", SOURCE, r["TEAM_ID"])
        if gid is None or tid is None:
            unmatched_game += 1
            continue
        pid = matcher.match(str(r["PLAYER_ID"]), r["PLAYER_NAME"], gid, tid)
        out[(gid, pid)] = {"game_id": gid, "player_id": pid, "source": SOURCE, "team_id": tid,
                           "starter": None, "did_not_play": False, "dnp_reason": None, "minutes": r["MIN"],
                           "plus_minus": r["PLUS_MINUS"], "fetch_id": f.fetch_id, **parse.box(r)}
    rows = list(out.values())
    for i in range(0, len(rows), 5000):
        upsert(s, PlayerBox, rows[i:i + 5000], ["game_id", "player_id", "source"],
               [c for c in rows[0] if c not in ("game_id", "player_id", "source")])
    return {"player_rows": len(rows), "unmatched_game_rows": unmatched_game, **matcher.stats}
