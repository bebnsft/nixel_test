"""python -m nixel_data <command>

  sessions [ROOT]                         list sessions (manifest summary)
  tables                                  list tables and the schema version
  load TABLE [ROOT] [--csv OUT]           print/export one table across all sessions
  query "SQL" [ROOT]                      DuckDB SQL over all tables, e.g.
                                          "SELECT gain_rb, median(vrms_full_uv) FROM noise_channel GROUP BY 1"
  to-nwb FILE.h5 OUT.nwb                  convert a Science-format recording to NWB
  noise FILE.h5 [--lsb-uv X]              quick noise summary of any Science-format recording
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nixel_data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sessions")
    s.add_argument("root", nargs="?", default="results")
    sub.add_parser("tables")
    s = sub.add_parser("load")
    s.add_argument("table")
    s.add_argument("root", nargs="?", default="results")
    s.add_argument("--csv")
    s = sub.add_parser("query")
    s.add_argument("sql")
    s.add_argument("root", nargs="?", default="results")
    s = sub.add_parser("to-nwb")
    s.add_argument("h5")
    s.add_argument("out")
    s = sub.add_parser("noise")
    s.add_argument("h5")
    s.add_argument("--lsb-uv", type=float)
    a = ap.parse_args(argv)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    from . import store
    from .schema import SCHEMA_VERSION, TABLES

    if a.cmd == "sessions":
        print(store.sessions(a.root).to_string(index=False))
    elif a.cmd == "tables":
        print(f"schema {SCHEMA_VERSION}")
        for t in TABLES.values():
            print(f"  {t.name:24s} {t.description}")
    elif a.cmd == "load":
        df = store.load(a.root, a.table)
        if a.csv:
            df.to_csv(a.csv, index=False)
            print(f"{len(df)} rows -> {a.csv}")
        else:
            print(df.to_string(max_rows=60))
    elif a.cmd == "query":
        print(store.query(a.root, a.sql).to_string(max_rows=100))
    elif a.cmd == "to-nwb":
        from .nwb import to_nwb
        from .recording import Recording

        print(to_nwb(Recording.read(a.h5), a.out))
    elif a.cmd == "noise":
        import numpy as np

        from .analysis import noise
        from .recording import Recording

        rec = Recording.read(a.h5)
        if a.lsb_uv:
            rec.lsb_uv, rec.lsb_source = a.lsb_uv, "user"
        cpv, src = noise.codes_per_v_from(rec)
        rows, _ = noise.noise_rows(rec, cpv)
        v = np.array([r["vrms_full_uv"] for r in rows])
        print(f"{rec.n_channels} ch, {rec.duration_s:.1f} s at {rec.fs:g} Hz, gain from {src}: "
              f"median {np.nanmedian(v):.2f} µVrms, p5 {np.nanpercentile(v, 5):.2f}, p95 {np.nanpercentile(v, 95):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
