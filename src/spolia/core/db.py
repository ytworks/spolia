"""The durable store.

One SQLite file holds docking progress and poses. Chosen over tens of thousands
of small files because it keeps the whole cache in one portable artifact (which
makes the recorded-pose test fixture trivial), avoids inode and rsync pain, and
lets ``dock status`` work from any process sharing the volume.

Concurrency rule: **writes go through the parent process only.** Workers return
results over private pipes and a single writer commits them. Many processes
writing one SQLite file is how a cache gets corrupted.

``docks.dock_key`` being the primary key is the whole resumability story: a
resumed run skips rows whose key matches and re-docks rows whose key differs,
so two sampling regimes can never be mixed into one cache.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id       TEXT PRIMARY KEY,
    command      TEXT NOT NULL,
    status       TEXT NOT NULL,
    started_at   REAL NOT NULL,
    updated_at   REAL NOT NULL,
    finished_at  REAL,
    total        INTEGER NOT NULL DEFAULT 0,
    done         INTEGER NOT NULL DEFAULT 0,
    cached       INTEGER NOT NULL DEFAULT 0,
    failed       INTEGER NOT NULL DEFAULT 0,
    jobs         INTEGER NOT NULL DEFAULT 1,
    host         TEXT,
    pid          INTEGER,
    params       TEXT,
    envelope     TEXT
);

CREATE TABLE IF NOT EXISTS docks (
    dock_key      TEXT PRIMARY KEY,
    fragment_id   TEXT NOT NULL,
    ligand_key    TEXT NOT NULL,
    receptor_key  TEXT NOT NULL,
    box_key       TEXT NOT NULL,
    status        TEXT NOT NULL,
    best_inter    REAL,
    best_total    REAL,
    best_vinardo  REAL,
    n_modes       INTEGER NOT NULL DEFAULT 0,
    heavy_atoms   INTEGER,
    torsdof       INTEGER,
    seed          INTEGER,
    wall_s        REAL,
    vina_version  TEXT,
    error         TEXT,
    run_id        TEXT,
    created_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_docks_fragment ON docks(fragment_id);
CREATE INDEX IF NOT EXISTS idx_docks_status   ON docks(status);
CREATE INDEX IF NOT EXISTS idx_docks_receptor ON docks(receptor_key, box_key);
CREATE INDEX IF NOT EXISTS idx_docks_score    ON docks(best_inter);

CREATE TABLE IF NOT EXISTS poses (
    dock_key    TEXT NOT NULL,
    mode_index  INTEGER NOT NULL,
    inter       REAL NOT NULL,
    total       REAL NOT NULL,
    intra       REAL,
    torsions    REAL,
    vinardo     REAL,
    n_atoms     INTEGER NOT NULL,
    heavy_atoms INTEGER NOT NULL,
    centroid_x  REAL NOT NULL,
    centroid_y  REAL NOT NULL,
    centroid_z  REAL NOT NULL,
    radius_max  REAL NOT NULL,
    in_pocket   REAL,
    coords      BLOB NOT NULL,
    coord_codec TEXT NOT NULL DEFAULT 'raw',
    atom_types  TEXT NOT NULL,
    PRIMARY KEY (dock_key, mode_index)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS idx_poses_inter ON poses(inter);
"""


@dataclass(slots=True)
class DockRow:
    dock_key: str
    fragment_id: str
    ligand_key: str
    receptor_key: str
    box_key: str
    status: str
    best_inter: float | None = None
    best_total: float | None = None
    best_vinardo: float | None = None
    n_modes: int = 0
    heavy_atoms: int | None = None
    torsdof: int | None = None
    seed: int | None = None
    wall_s: float | None = None
    vina_version: str | None = None
    error: str | None = None
    run_id: str | None = None


def connect(path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    """Open the store, creating and migrating it if needed.

    ``read_only=True`` creates nothing and raises when there is no usable
    database. Prefer :func:`reader`, which answers the same question without
    the caller having to test for the file first.
    """
    if read_only:
        con = reader(path)
        if con is None:
            raise FileNotFoundError(path)
        return con
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30.0, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        # Refuse newer stores before applying this version's schema or pragmas.
        _check_schema_version(con)
        # WAL lets a reader (dock status) proceed while the writer commits.
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.executescript(_SCHEMA)
        _migrate(con)
    except sqlite3.DatabaseError as exc:
        con.close()
        # A file that is not a database at all -- truncated, or something else
        # entirely under that name. Raising sqlite3's own error made it an
        # INTERNAL "report this bug" when it is the caller's directory to fix.
        from spolia.core.errors import WorkdirDatabaseCorrupt

        raise WorkdirDatabaseCorrupt(
            f"{path} is not a readable SQLite database: {exc}",
            details={"path": str(path), "sqlite_error": str(exc)},
        ) from exc
    except BaseException:
        con.close()
        raise
    return con


def _read_only_uri(path: Path, *, snapshot: bool = False) -> str:
    """A ``file:`` URI for ``path``, with reserved characters encoded.

    Pasting the path after ``file:`` let ``#`` and ``?`` in a workdir name be
    read as URI delimiters: SQLite then opened a *different*, empty database
    -- outside the workdir -- and every query failed with "no such table".
    """
    path = path.resolve()
    uri = f"{path.as_uri()}?mode=ro"
    # Opening a checkpointed WAL store in mode=ro creates empty -wal/-shm
    # files. A short preview of a quiescent store can read the main file
    # directly. Ordinary readers and live or uncheckpointed databases need
    # SQLite's normal locking, change detection and journal handling.
    if snapshot and not any(
        path.with_name(path.name + suffix).exists()
        for suffix in ("-wal", "-shm", "-journal")
    ):
        uri += "&immutable=1"
    return uri


def is_initialized(path: Path, *, snapshot: bool = False) -> bool:
    """Whether ``path`` is a database with this project's tables in it.

    A file's existence is not the question. A zero-byte ``spolia.sqlite`` is
    what an interrupted first write leaves behind, and treating it as a
    database turned every read into "no such table: docks", reported as an
    INTERNAL bug rather than as an empty cache.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        con = sqlite3.connect(
            _read_only_uri(path, snapshot=snapshot), uri=True, timeout=30.0
        )
    except sqlite3.Error:
        return False
    try:
        row = con.execute(
            "SELECT COUNT(*) AS n FROM sqlite_master"
            " WHERE type='table' AND name IN ('docks','poses','meta')"
        ).fetchone()
        return bool(row and int(row[0]) == 3)
    except sqlite3.DatabaseError:
        return False
    finally:
        con.close()


def reader(path: Path, *, snapshot: bool = False) -> sqlite3.Connection | None:
    """A read-only connection, or None when there is no usable database yet.

    One door into the store: it encodes the path, treats an uninitialized file
    as absent, and applies the *same* schema-version check the writable path
    applies -- so a preview cannot report success on a database the real run
    would refuse. A short dry-run preview can request a snapshot to keep
    related queries consistent and avoid creating WAL sidecars on idle stores.
    """
    if not is_initialized(path, snapshot=snapshot):
        return None
    con = sqlite3.connect(_read_only_uri(path, snapshot=snapshot), uri=True, timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        if snapshot:
            con.execute("BEGIN")
        _check_schema_version(con)
    except BaseException:
        con.close()
        raise
    return con


@contextmanager
def read_transaction(
    path: Path, *, preview: bool = False
) -> Iterator[sqlite3.Connection | None]:
    """Read related queries from one snapshot, releasing it before computation.

    A regular reader must participate in WAL locking even when the database
    was idle at open time. Only a dry run can use the immutable preview path.
    """
    con = reader(path, snapshot=preview)
    try:
        if con is not None and not con.in_transaction:
            con.execute("BEGIN")
        yield con
    finally:
        if con is not None:
            con.close()


def _check_schema_version(con: sqlite3.Connection) -> int | None:
    """Refuse a database written by a newer spolia. Writes nothing.

    Shared by both doors: it used to live only on the writable path, so
    ``--dry-run`` reported "verified at version 2" for a database the real
    run rejected with exit 13.
    """
    try:
        found = con.execute(
            "SELECT value FROM meta WHERE key='schema_version'"
        ).fetchone()
    except sqlite3.DatabaseError:
        return None
    if found is None:
        return None
    try:
        version = int(found["value"])
    except (TypeError, ValueError) as exc:
        from spolia.core.errors import WorkdirDatabaseCorrupt

        raise WorkdirDatabaseCorrupt(
            "The pose database contains an invalid schema version.",
            details={"version": found["value"]},
            hint="Restore the pose database from an intact copy and run spolia status --json.",
        ) from exc
    if version > SCHEMA_VERSION:
        from spolia.core.errors import WorkdirVersionMismatch

        raise WorkdirVersionMismatch(
            f"The pose database was written by a newer spolia "
            f"(schema {version} > {SCHEMA_VERSION}).",
            details={"found": version, "supported": SCHEMA_VERSION},
            hint="Upgrade spolia, or point --workdir at a different directory.",
        )
    return version


def _migrate(con: sqlite3.Connection) -> None:
    """Upgrade on write. Existing float32 blobs never need to be rewritten."""
    if _check_schema_version(con) == SCHEMA_VERSION:
        return
    with ligand_commit(con):
        columns = {r["name"] for r in con.execute("PRAGMA table_info(poses)")}
        if "coord_codec" not in columns:
            con.execute(
                "ALTER TABLE poses ADD COLUMN coord_codec TEXT NOT NULL DEFAULT 'raw'"
            )
        con.execute(
            "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )


def coordinate_bytes(row: Any) -> bytes:
    """Decode a pose in v1 or v2. The codec belongs to the row, not the config."""
    from spolia.core.errors import WorkdirDatabaseCorrupt

    # sqlite3.Row membership tests values. A v1 row has no codec column.
    try:
        codec = row["coord_codec"]
    except (IndexError, KeyError):
        codec = "raw"
    expected = int(row["n_atoms"]) * 12
    data = row["coords"]
    if not isinstance(data, bytes):
        data = None
    elif codec == "zstd":
        import zstandard

        try:
            if zstandard.frame_content_size(data) == expected:
                data = zstandard.ZstdDecompressor().decompress(
                    data, max_output_size=expected, allow_extra_data=False
                )
            else:
                data = None
        except zstandard.ZstdError:
            data = None
    elif codec != "raw":
        data = None
    if data is None or len(data) != expected:
        raise WorkdirDatabaseCorrupt(
            "A stored pose has an invalid coordinate payload.",
            details={"codec": codec, "expected_bytes": expected},
            hint="Check the pose database and restore an intact copy, then run spolia status --json.",
        )
    return data


@contextmanager
def writer(path: Path) -> Iterator[sqlite3.Connection]:
    """Single-writer context. All inserts funnel through here."""
    con = connect(path)
    try:
        yield con
    finally:
        con.close()


def start_run(
    con: sqlite3.Connection,
    *,
    run_id: str,
    command: str,
    total: int,
    jobs: int,
    host: str,
    pid: int,
    params: dict[str, Any] | None = None,
) -> None:
    now = time.time()
    con.execute(
        "INSERT OR REPLACE INTO runs"
        "(run_id, command, status, started_at, updated_at, total, jobs, host, pid, params)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            command,
            "running",
            now,
            now,
            total,
            jobs,
            host,
            pid,
            json.dumps(params or {}, sort_keys=True),
        ),
    )


def heartbeat(
    con: sqlite3.Connection,
    *,
    run_id: str,
    done: int,
    cached: int,
    failed: int,
) -> None:
    """Progress row update, so polling works however the run was launched."""
    con.execute(
        "UPDATE runs SET updated_at=?, done=?, cached=?, failed=? WHERE run_id=?",
        (time.time(), done, cached, failed, run_id),
    )


def finish_run(
    con: sqlite3.Connection,
    *,
    run_id: str,
    status: str,
    envelope: dict[str, Any] | None = None,
) -> None:
    con.execute(
        "UPDATE runs SET status=?, finished_at=?, updated_at=?, envelope=? WHERE run_id=?",
        (
            status,
            time.time(),
            time.time(),
            json.dumps(envelope) if envelope is not None else None,
            run_id,
        ),
    )


def get_run(con: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
    return con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()


def latest_run(con: sqlite3.Connection, command: str | None = None) -> sqlite3.Row | None:
    if command:
        return con.execute(
            "SELECT * FROM runs WHERE command=? ORDER BY started_at DESC LIMIT 1",
            (command,),
        ).fetchone()
    return con.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()


def existing_dock_keys(
    con: sqlite3.Connection, *, receptor_key: str, box_key: str
) -> dict[str, str]:
    """``dock_key -> status`` for this receptor and box."""
    rows = con.execute(
        "SELECT dock_key, status FROM docks WHERE receptor_key=? AND box_key=?",
        (receptor_key, box_key),
    ).fetchall()
    return {r["dock_key"]: r["status"] for r in rows}


def upsert_dock(con: sqlite3.Connection, row: DockRow) -> None:
    con.execute(
        "INSERT OR REPLACE INTO docks"
        "(dock_key, fragment_id, ligand_key, receptor_key, box_key, status,"
        " best_inter, best_total, best_vinardo, n_modes, heavy_atoms, torsdof,"
        " seed, wall_s, vina_version, error, run_id, created_at)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            row.dock_key,
            row.fragment_id,
            row.ligand_key,
            row.receptor_key,
            row.box_key,
            row.status,
            row.best_inter,
            row.best_total,
            row.best_vinardo,
            row.n_modes,
            row.heavy_atoms,
            row.torsdof,
            row.seed,
            row.wall_s,
            row.vina_version,
            row.error,
            row.run_id,
            time.time(),
        ),
    )


def insert_poses(
    con: sqlite3.Connection,
    dock_key: str,
    poses: Sequence[dict[str, Any]],
    *,
    compress_poses: bool = False,
) -> None:
    encoder = None
    if compress_poses:
        import zstandard

        encoder = zstandard.ZstdCompressor(write_checksum=True)
    con.executemany(
        "INSERT OR REPLACE INTO poses"
        "(dock_key, mode_index, inter, total, intra, torsions, vinardo, n_atoms,"
        " heavy_atoms, centroid_x, centroid_y, centroid_z, radius_max, in_pocket,"
        " coords, atom_types, coord_codec) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                dock_key,
                p["mode_index"],
                p["inter"],
                p["total"],
                p.get("intra"),
                p.get("torsions"),
                p.get("vinardo"),
                p["n_atoms"],
                p["heavy_atoms"],
                p["centroid"][0],
                p["centroid"][1],
                p["centroid"][2],
                p["radius_max"],
                p.get("in_pocket"),
                encoder.compress(p["coords"]) if encoder else p["coords"],
                p["atom_types"],
                "zstd" if encoder else "raw",
            )
            for p in poses
        ],
    )


def delete_poses(con: sqlite3.Connection, dock_key: str) -> None:
    con.execute("DELETE FROM poses WHERE dock_key=?", (dock_key,))


@contextmanager
def ligand_commit(con: sqlite3.Connection) -> Iterator[None]:
    """One ligand's rows, committed together or not at all.

    The connection is in autocommit mode, so writing the dock row and then its
    poses left a window in which the dock read as ``status='ok'`` with no
    poses. An interrupt inside that window is permanent damage: ``--resume``
    skips the key as finished and the poses stay missing.
    """
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        con.execute("ROLLBACK")
        raise
    con.execute("COMMIT")


@dataclass(frozen=True, slots=True)
class DockState:
    """What a stored dock can answer, as opposed to merely that it exists."""

    status: str
    #: Poses actually stored.
    poses: int
    #: Poses the docking produced, whatever was stored of them.
    n_modes: int

    def satisfies(self, store_poses: str) -> bool:
        """Whether this row already answers a request for ``store_poses``.

        ``status='ok'`` is not enough, and neither is "more than one pose":
        a dock that genuinely produced a single mode satisfies ``all``, while
        one that produced three and stored two does not. The comparison has
        to be against the dock's own mode count.
        """
        if self.status != "ok":
            return False
        if store_poses == "none":
            return True
        if store_poses == "best":
            return self.poses >= 1
        return self.poses >= max(1, self.n_modes)


def dock_pose_counts(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    dock_keys: Collection[str] | None = None,
) -> dict[str, DockState]:
    """``dock_key`` -> what that stored dock can answer."""
    args: list[Any] = [receptor_key, box_key]
    sql = (
        "SELECT d.dock_key, d.status, d.n_modes, COUNT(p.mode_index) AS n_poses"
        " FROM docks d LEFT JOIN poses p USING(dock_key)"
        " WHERE d.receptor_key=? AND d.box_key=?"
    )
    sql += _scope(dock_keys, args, "d.dock_key", con=con)
    rows = con.execute(sql + " GROUP BY d.dock_key, d.status, d.n_modes", args)
    return {
        r["dock_key"]: DockState(
            status=r["status"],
            poses=int(r["n_poses"]),
            n_modes=int(r["n_modes"] or 0),
        )
        for r in rows
    }


#: Above this many keys, bind them through a temp table instead of one SQL
#: variable each. SQLite's variable limit is commonly 999 and at best 32766,
#: so a restriction whose variable count grows with the library size fails on
#: a large one -- 32,766 fragments raised "too many SQL variables".
_INLINE_SCOPE_MAX = 500

_SCOPE_TABLE = "spolia_scope_keys"


def _scope(
    dock_keys: Collection[str] | None,
    args: list[Any],
    column: str = "dock_key",
    *,
    con: sqlite3.Connection | None = None,
) -> str:
    """An optional ``dock_key`` restriction, as SQL plus bound arguments.

    Every read that feeds selection or status must be able to say *which*
    docks it means: "all poses for this receptor and box" silently mixes in
    other libraries and other dock parameters.

    Large key sets go through a temp table, which works on a read-only
    connection because TEMP lives in its own database.
    """
    if dock_keys is None:
        return ""
    keys = sorted(dock_keys)
    if not keys:
        return " AND 0"
    if con is not None and len(keys) > _INLINE_SCOPE_MAX:
        con.execute(f"DROP TABLE IF EXISTS temp.{_SCOPE_TABLE}")
        con.execute(f"CREATE TEMP TABLE {_SCOPE_TABLE}(key TEXT PRIMARY KEY)")
        con.executemany(
            f"INSERT OR IGNORE INTO {_SCOPE_TABLE} VALUES(?)", [(k,) for k in keys]
        )
        return f" AND {column} IN (SELECT key FROM temp.{_SCOPE_TABLE})"
    args.extend(keys)
    return f" AND {column} IN ({','.join('?' * len(keys))})"


def _dock_filter(
    con: sqlite3.Connection,
    receptor_key: str,
    box_key: str,
    status: str | None,
    dock_keys: Collection[str] | None,
) -> tuple[str, list[Any]]:
    """Apply the same scope and outcome to the page and its total."""
    sql = " WHERE receptor_key=? AND box_key=?"
    args: list[Any] = [receptor_key, box_key]
    if status == "failed":
        sql += " AND status != 'ok'"
    elif status is not None:
        sql += " AND status=?"
        args.append(status)
    return sql + _scope(dock_keys, args, con=con), args


def count_docks(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    status: str | None = None,
    dock_keys: Collection[str] | None = None,
) -> int:
    where, args = _dock_filter(con, receptor_key, box_key, status, dock_keys)
    return int(con.execute("SELECT COUNT(*) FROM docks" + where, args).fetchone()[0])


def count_poses(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    dock_keys: Collection[str] | None = None,
) -> int:
    args: list[Any] = [receptor_key, box_key]
    # ``d.status='ok'`` matches load_poses: a failed re-dock leaves its old
    # pose rows behind, and counting those made "poses are available"
    # disagree with "poses can be loaded" -- so a caller was told selection
    # could run and then got POSES_NOT_CACHED from the same database.
    sql = (
        "SELECT COUNT(*) AS n FROM poses p JOIN docks d USING(dock_key)"
        " WHERE d.receptor_key=? AND d.box_key=? AND d.status='ok'"
    )
    sql += _scope(dock_keys, args, "d.dock_key", con=con)
    return int(con.execute(sql, args).fetchone()["n"])


def stored_modes(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    dock_keys: Collection[str],
) -> list[tuple[str, str, str | None, float]]:
    """Sorted mode IDs and the generation of each successful in-scope dock.

    A replacement can change every coordinate and score while preserving
    the mode IDs. The writer commits the generation with the replacement
    poses, so even status can identify it without reading coordinate blobs.
    """
    args: list[Any] = [receptor_key, box_key]
    sql = (
        "SELECT dk, group_concat(mode_index), run_id, created_at FROM ("
        "SELECT p.dock_key AS dk, p.mode_index, d.run_id, d.created_at"
        " FROM poses p JOIN docks d USING(dock_key)"
        " WHERE d.receptor_key=? AND d.box_key=? AND d.status='ok'"
        + _scope(dock_keys, args, "d.dock_key", con=con)
        + " ORDER BY p.dock_key, p.mode_index) GROUP BY dk ORDER BY dk"
    )
    return [(r[0], r[1], r[2], r[3]) for r in con.execute(sql, args)]


def score_summary(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    dock_keys: Collection[str] | None = None,
) -> dict[str, float] | None:
    args: list[Any] = [receptor_key, box_key]
    rows = con.execute(
        "SELECT best_inter FROM docks WHERE receptor_key=? AND box_key=?"
        " AND status='ok' AND best_inter IS NOT NULL"
        + _scope(dock_keys, args, con=con)
        + " ORDER BY best_inter",
        args,
    ).fetchall()
    values = [r["best_inter"] for r in rows]
    if not values:
        return None

    def at(fraction: float) -> float:
        return float(values[min(len(values) - 1, int(fraction * len(values)))])

    return {
        "min": float(values[0]),
        "p05": at(0.05),
        "median": at(0.5),
        "p95": at(0.95),
        "max": float(values[-1]),
        "n": len(values),
    }


def list_docks(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
    order: str = "score",
    dock_keys: Collection[str] | None = None,
) -> list[sqlite3.Row]:
    # NULLs last: a failed dock has no score and must not head a "best" listing.
    order_sql = {
        "score": "best_inter IS NULL, best_inter ASC",
        "fragment-id": "fragment_id ASC",
        "modes": "n_modes DESC",
    }.get(order, "best_inter IS NULL, best_inter ASC")
    where, args = _dock_filter(con, receptor_key, box_key, status, dock_keys)
    sql = f"SELECT * FROM docks{where} ORDER BY {order_sql}, dock_key LIMIT ? OFFSET ?"
    args += [limit, offset]
    return con.execute(sql, args).fetchall()


def load_poses(
    con: sqlite3.Connection,
    *,
    receptor_key: str,
    box_key: str,
    dock_keys: Collection[str] | None = None,
    mode_index: int | None = None,
    limit: int | None = None,
) -> Iterator[sqlite3.Row]:
    """Read successful poses in scope, applying the export limit after filtering."""
    args: list[Any] = [receptor_key, box_key]
    sql = (
        "SELECT p.*, d.fragment_id, d.ligand_key FROM poses p JOIN docks d USING(dock_key)"
        " WHERE d.receptor_key=? AND d.box_key=? AND d.status='ok'"
    )
    sql += _scope(dock_keys, args, "d.dock_key", con=con)
    if mode_index is not None:
        sql += " AND p.mode_index=?"
        args.append(mode_index)
    sql += " ORDER BY p.inter, p.dock_key, p.mode_index"
    if limit is not None:
        sql += " LIMIT ?"
        args.append(limit)
    yield from con.execute(sql, args)
