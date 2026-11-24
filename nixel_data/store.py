"""Session store: one folder per bench sitting, holding the manifest, raw recordings and Parquet tables.

  <root>/<session_id>/
    manifest.json                 who/when/device/firmware/capabilities/config + one entry per run
    SCHEMA.md                     data dictionary
    raw/<recording_id>.h5         Science-format HDF5
    tables/<table>/<run_id>.parquet   append-only: each run writes its own file, nothing is rewritten
    reports/<run_id>/             summary.md + plots for humans

Reading across sessions:  load("results", "noise_channel")  or  query("results", "SELECT ... FROM noise_channel")
"""
from __future__ import annotations

import datetime as dt
import getpass
import json
import platform
import re
from pathlib import Path

import pandas as pd

from . import __version__
from .recording import Recording
from .schema import SCHEMA_VERSION, TABLES, describe, validate


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(s)).strip("-")[:60]


class Session:
    def __init__(self, path: Path, manifest: dict):
        self.path, self.manifest = Path(path), manifest

    @property
    def id(self):
        return self.manifest["session_id"]

    # ---------------- lifecycle
    @classmethod
    def create(cls, root, device: dict, capabilities: dict, config: dict, operator: str | None = None,
               notes: str = "", tag: str = "") -> "Session":
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        sid = "_".join(x for x in (stamp, _slug(device.get("serial") or "nodevice"), _slug(tag)) if x)
        path = Path(root) / sid
        (path / "raw").mkdir(parents=True, exist_ok=True)
        (path / "tables").mkdir(exist_ok=True)
        (path / "reports").mkdir(exist_ok=True)
        manifest = {
            "session_id": sid, "schema_version": SCHEMA_VERSION, "package": f"nixel_data {__version__}",
            "created_utc": _now(), "operator": operator or getpass.getuser(), "host": platform.node(),
            "platform": platform.platform(), "python": platform.python_version(), "notes": notes,
            "device": device, "capabilities": _cap_summary(capabilities), "config": config, "runs": [],
        }
        s = cls(path, manifest)
        (path / "SCHEMA.md").write_text(describe())
        s.save()
        return s

    @classmethod
    def open(cls, path) -> "Session":
        path = Path(path)
        return cls(path, json.loads((path / "manifest.json").read_text()))

    def save(self):
        (self.path / "manifest.json").write_text(json.dumps(self.manifest, indent=1, default=str))

    # ---------------- runs
    def new_run(self, test: str, **info) -> "Run":
        n = sum(1 for r in self.manifest["runs"] if r["test"] == test) + 1
        run = Run(self, f"{test}-{n:02d}", test)
        self.manifest["runs"].append({"run_id": run.id, "test": test, "started_utc": _now(), "ended_utc": None,
                                      "status": "running", "notes": [], "tables": {}, "recordings": [],
                                      "report_dir": str(run.report_dir.relative_to(self.path)), **info})
        self.save()
        return run

    def _entry(self, run_id):
        return next(r for r in self.manifest["runs"] if r["run_id"] == run_id)


class Run:
    def __init__(self, session: Session, run_id: str, test: str):
        self.session, self.id, self.test = session, run_id, test
        self.report_dir = session.path / "reports" / run_id
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self._buf: dict[str, list] = {}
        self._n_rec = 0

    @property
    def keys(self):
        return {"session_id": self.session.id, "run_id": self.id, "test": self.test}

    def add(self, table: str, rows):
        rows = [rows] if isinstance(rows, dict) else list(rows)
        self._buf.setdefault(table, []).extend({**self.keys, **r} for r in rows)

    def rows(self, table: str) -> list[dict]:
        return self._buf.get(table, [])

    def save_recording(self, rec: Recording, label: str = "", extra: dict | None = None) -> str:
        """Write raw HDF5 and register it in the `recordings` table. Returns recording_id."""
        self._n_rec += 1
        rid = f"{self.id}_{self._n_rec:03d}" + (f"_{_slug(label)}" if label else "")
        rec.meta.update({**self.keys, "recording_id": rid})
        rec.meta.setdefault("started_utc", _now())
        rel = Path("raw") / f"{rid}.h5"
        rec.write(self.session.path / rel)
        self.add("recordings", {"recording_id": rid, "path": str(rel), "n_frames": rec.n_frames, "duration_s": rec.duration_s,
                                "lsb_uv": rec.lsb_uv, "lsb_source": rec.lsb_source, "started_utc": rec.meta["started_utc"],
                                "seq_gaps": rec.seq_gaps(), "input_condition": rec.meta.get("input_condition"),
                                "medium": rec.meta.get("medium"), **(extra or {})})
        self.session._entry(self.id)["recordings"].append(str(rel))
        return rid

    def note(self, msg: str):
        self.session._entry(self.id)["notes"].append(msg)

    def finish(self, status="ok", **info):
        """Validate and write every buffered table, close the run in the manifest."""
        entry = self.session._entry(self.id)
        for table, rows in self._buf.items():
            if not rows:
                continue
            df = validate(table, rows)
            d = self.session.path / "tables" / table
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{self.id}.parquet"
            df.to_parquet(f, index=False)
            entry["tables"][table] = {"path": str(f.relative_to(self.session.path)), "rows": len(df)}
        entry.update(status=status, ended_utc=_now(), **info)
        self.session.save()
        self._buf.clear()


# ---------------- reading across sessions
def sessions(root) -> pd.DataFrame:
    rows = []
    for m in sorted(Path(root).glob("*/manifest.json")):
        j = json.loads(m.read_text())
        rows.append({"session_id": j["session_id"], "created_utc": j["created_utc"], "operator": j.get("operator"),
                     "device_serial": j.get("device", {}).get("serial"), "firmware": j.get("device", {}).get("firmware_version"),
                     "register_access": j.get("capabilities", {}).get("register_write"), "schema_version": j["schema_version"],
                     "runs": ", ".join(f"{r['run_id']}:{r['status']}" for r in j["runs"]), "path": str(m.parent)})
    return pd.DataFrame(rows)


def load(root, table: str, session_ids=None) -> pd.DataFrame:
    """All rows of one table across sessions (optionally filtered), schema-typed."""
    if table not in TABLES:
        raise KeyError(f"unknown table {table}; known: {list(TABLES)}")
    files = sorted(Path(root).glob(f"*/tables/{table}/*.parquet"))
    if session_ids is not None:
        files = [f for f in files if f.parts[-4] in set(session_ids)]
    if not files:
        return validate_empty(table)
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def validate_empty(table):
    t = TABLES[table]
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in t.columns.items()})


def query(root, sql: str) -> pd.DataFrame:
    """SQL over every table in every session (pip install duckdb). Tables are views named after the schema."""
    import duckdb

    con = duckdb.connect()
    root = Path(root)
    for t in TABLES:
        files = sorted(root.glob(f"*/tables/{t}/*.parquet"))
        if files:
            lst = ", ".join(f"'{f.as_posix()}'" for f in files)
            con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet([{lst}], union_by_name=true)")
    return con.execute(sql).df()


def _cap_summary(caps: dict) -> dict:
    r = caps.get("registers", {}) or {}
    return {"register_write": r.get("write"), "register_read": r.get("read"), "raw_spi_words": r.get("send_words"),
            "scratch_roundtrip": r.get("scratch_roundtrip"), "same_electrode_ok": (caps.get("schemes") or {}).get("same_electrode"),
            "accepted": caps.get("accepted"), "probe_session": caps.get("session_id")}
