"""Convert a Recording (Science HDF5) to a real NWB 2.x file (pip install pynwb).

Mapping:
  electrodes table   one row per recorded channel, with custom columns electrode_id / reference_id / channel_id /
                     panel / local / nixel / is_lfp, so differential pairs survive (NWB has no per-channel reference)
  ElectricalSeries   int32 codes with conversion = lsb_uv * 1e-6 (-> volts); device timestamps when frames were
                     dropped, a fixed rate otherwise
  Suite metadata     the meta JSON goes into NWBFile.notes; test/config go into the session description
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np

from .recording import Recording


def to_nwb(rec: Recording, path, layout=None, experimenter: str | None = None, institution: str | None = None) -> Path:
    try:
        from pynwb import NWBHDF5IO, NWBFile
        from pynwb.ecephys import ElectricalSeries
    except ImportError as e:
        raise ImportError("NWB export needs pynwb: pip install pynwb") from e

    if not rec.lsb_uv:
        raise ValueError("NWB needs a conversion to volts; this recording has no lsb_uv")
    start = rec.meta.get("started_utc") or rec.meta.get("session_start_time") or dt.datetime.now(dt.timezone.utc).isoformat()
    try:
        t0 = dt.datetime.fromisoformat(start)
    except ValueError:
        t0 = dt.datetime.now(dt.timezone.utc)
    if t0.tzinfo is None:
        t0 = t0.replace(tzinfo=dt.timezone.utc)
    m = rec.meta
    nwb = NWBFile(session_description=f"NYX1-512 {m.get('test', 'recording')} · {m.get('config_key', '')} · "
                                      f"input={m.get('input_condition', '?')} · medium={m.get('medium', '?')}",
                  identifier=str(m.get("recording_id") or Path(rec.path or "rec").stem),
                  session_start_time=t0, session_id=m.get("session_id"),
                  experimenter=[experimenter] if experimenter else None, institution=institution,
                  notes=json.dumps(m, default=str)[:60000])
    dev = nwb.create_device(name="NYX1-512", description="Science Corporation NYX1-512 on SciFi 2 (Synapse)")
    groups = {}
    for col, desc in (("electrode_id", "Synapse electrode id of the measuring input"),
                      ("reference_id", "Synapse electrode id of the reference input (same as electrode_id = shorted)"),
                      ("channel_id", "Synapse logical channel id"), ("panel", "NYX1 panel 0-3"),
                      ("local", "electrode index within panel 0-127"), ("nixel", "NYX1 nixel 0-255"),
                      ("is_lfp", "LFP nixel (local electrodes 0-7)")):
        nwb.add_electrode_column(name=col, description=desc)
    refs = rec.reference_ids if rec.reference_ids is not None else np.full(rec.n_channels, -1)
    chans = rec.channel_ids if rec.channel_ids is not None else np.arange(rec.n_channels)
    for k, e in enumerate(rec.electrode_ids):
        e = int(e)
        if layout is not None:
            p, loc = layout.split(e)
            nix, lfp = layout.nixel_of(e), layout.is_lfp(e)
        else:
            p, loc, nix, lfp = e // 128, e % 128, (e // 128) * 64 + (e % 128) // 2, (e % 128) < 8
        if p not in groups:
            groups[p] = nwb.create_electrode_group(name=f"panel{p}", description=f"NYX1 panel {p}", location="unknown", device=dev)
        nwb.add_electrode(group=groups[p], location="unknown", electrode_id=e, reference_id=int(refs[k]),
                          channel_id=int(chans[k]), panel=int(p), local=int(loc), nixel=int(nix), is_lfp=bool(lfp))
    region = nwb.create_electrode_table_region(list(range(rec.n_channels)), "all recorded channels")
    kw = dict(name="ElectricalSeries", data=rec.data, electrodes=region, conversion=float(rec.lsb_uv) * 1e-6,
              description=f"ADC codes; lsb {rec.lsb_uv} uV ({rec.lsb_source}); ping-pong offset NOT removed")
    if rec.seq_gaps() and rec.ts_ns is not None:
        ts = (rec.ts_ns.astype(np.int64) - int(rec.ts_ns[0])) / 1e9
        es = ElectricalSeries(timestamps=ts, **kw)
    else:
        es = ElectricalSeries(rate=float(rec.fs), starting_time=0.0, **kw)
    nwb.add_acquisition(es)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NWBHDF5IO(str(path), "w") as io:
        io.write(nwb)
    return path
