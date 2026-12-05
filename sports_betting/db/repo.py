from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import ColumnElement, inspect, select
from sqlalchemy.dialects.postgresql import distinct_on
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

MAX_PARAMS = 60_000  # Postgres allows 65,535 bind parameters per statement


def upsert(
    session: Session,
    model: type,
    rows: Sequence[dict[str, Any]],
    conflict_cols: Sequence[str],
    update_cols: Sequence[str] | None = None,
) -> None:
    """INSERT ... ON CONFLICT (conflict_cols) DO UPDATE SET update_cols (or DO NOTHING).
    Batches rows so a statement never exceeds Postgres' 65,535 bind-parameter limit."""
    if not rows:
        return
    rows = list(rows)
    batch = max(1, MAX_PARAMS // max(len(rows[0]), 1))
    for i in range(0, len(rows), batch):
        stmt = pg_insert(model).values(rows[i:i + batch])
        if update_cols:
            stmt = stmt.on_conflict_do_update(
                index_elements=list(conflict_cols), set_={c: stmt.excluded[c] for c in update_cols}
            )
        else:
            stmt = stmt.on_conflict_do_nothing(index_elements=list(conflict_cols))
        session.execute(stmt)


def _norm(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float, Decimal)):
        return round(float(v), 6)
    return v


def append_if_changed(
    session: Session,
    model: type,
    rows: Sequence[dict[str, Any]],
    *,
    key: Sequence[str],
    compare: Sequence[str],
    scope: ColumnElement[bool],
    observed_at: datetime,
    fetch_id: int,
    tombstones: bool = True,
) -> dict[str, int]:
    """Append snapshot rows whose `compare` values differ from the latest stored row for the same `key`.

    `scope` must select exactly the keys this fetch is authoritative for (e.g. one game's props from one
    book). With `tombstones`, keys in scope whose latest row has values but that are absent from `rows`
    get a row with all `compare` columns NULL, so point-in-time reads see that they disappeared.
    """
    key_cols = [getattr(model, k) for k in key]
    latest_q = (
        select(model).where(scope).ext(distinct_on(*key_cols)).order_by(*key_cols, model.observed_at.desc())
    )
    latest = {tuple(getattr(r, k) for k in key): r for r in session.scalars(latest_q)}

    def values(obj: Any, getter) -> tuple:
        return tuple(_norm(getter(obj, c)) for c in compare)

    new_rows: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    for row in rows:
        k = tuple(row[c] for c in key)
        if k in seen:
            continue
        seen.add(k)
        prev = latest.get(k)
        if prev is None or values(prev, getattr) != values(row, dict.get):
            new_rows.append({**row, "observed_at": observed_at, "fetch_id": fetch_id})

    n_tomb = 0
    if tombstones:
        cols = [c.key for c in inspect(model).column_attrs if c.key != "id"]
        for k, prev in latest.items():
            if k in seen or all(getattr(prev, c) is None for c in compare):
                continue
            tomb = {c: getattr(prev, c) for c in cols}
            tomb.update({c: None for c in compare})
            tomb.update(observed_at=observed_at, fetch_id=fetch_id)
            new_rows.append(tomb)
            n_tomb += 1

    if new_rows:
        all_keys = set().union(*new_rows)
        session.execute(pg_insert(model), [{k: r.get(k) for k in all_keys} for r in new_rows])
    n_new = len(new_rows) - n_tomb
    return {"inserted": n_new, "tombstoned": n_tomb, "unchanged": len(seen) - n_new}
