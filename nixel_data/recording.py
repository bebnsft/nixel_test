"""Raw recordings in Science's Synapse HDF5 layout (what `synapsectl read --output`, the DiskWriter node and
Science's desktop app write), so files from this suite open in Science's tools and vice versa.

Science layout (synapse-python 2.10, cli/streaming.py):
  /acquisition/ElectricalSeries       int32, flat: frame after frame, `width` samples per frame
  /acquisition/timestamp_ns           uint64 device timestamps, one per frame
  /acquisition/unix_timestamp_ns      uint64
  /acquisition/sequence_number        uint64
  attrs: sample_rate_hz, lsb_uv, session_start_time, session_description (optional)
  /general/device                     attrs: device_type
  /general/extracellular_ephys/electrodes/{id, channel_id, channel_type}   one row per frame entry
                                      attrs: id_source, gpio_channel_id_offset
Our additions (ignored by Science's readers):
  /general/extracellular_ephys/electrodes/reference_id
  /general/nixel_test                 attrs: meta_json (test, config, read-back, input condition, ids, events, ...)
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GPIO_CHANNEL_ID_OFFSET = 1_000_000


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class Recording:
    data: np.ndarray                      # (n_frames, n_channels) int32 ADC codes
    fs: float
    electrode_ids: np.ndarray             # (n_channels,) measuring electrode per column
    channel_ids: np.ndarray | None = None
    reference_ids: np.ndarray | None = None
    seq: np.ndarray | None = None
    ts_ns: np.ndarray | None = None
    unix_ts_ns: np.ndarray | None = None
    lsb_uv: float | None = None           # input-referred µV per code, if known
    lsb_source: str = "unknown"           # device | internal_dac | nominal | unknown
    meta: dict = field(default_factory=dict)
    path: str | None = None

    # ---------------- basics
    @property
    def n_frames(self) -> int:
        return int(self.data.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.data.shape[1]) if self.data.ndim == 2 else len(self.electrode_ids)

    @property
    def duration_s(self) -> float:
        if self.ts_ns is not None and len(self.ts_ns) > 1:
            return float((int(self.ts_ns[-1]) - int(self.ts_ns[0])) / 1e9)
        return self.n_frames / self.fs if self.fs else 0.0

    @property
    def recording_id(self) -> str | None:
        return self.meta.get("recording_id")

    def uv(self) -> np.ndarray:
        if not self.lsb_uv:
            raise ValueError("lsb_uv unknown for this recording; analyses must supply per-channel gain")
        return self.data.astype(np.float64) * self.lsb_uv

    def seq_gaps(self) -> int:
        return int(np.sum(np.diff(self.seq.astype(np.int64)) != 1)) if self.seq is not None and len(self.seq) > 1 else 0

    # ---------------- construction
    @classmethod
    def from_capture(cls, cap, channels, lsb_uv=None, lsb_source="unknown", meta=None) -> "Recording":
        """From a rig Capture plus the BBConfig channel tuples ((id, electrode, reference), ...)."""
        ch = np.asarray(channels, dtype=np.int64).reshape(-1, 3) if len(channels) else np.zeros((0, 3), np.int64)
        data = cap.data if cap.data.size else np.zeros((0, len(ch)), np.int32)
        return cls(data=data.astype(np.int32, copy=False), fs=float(cap.fs), electrode_ids=ch[:, 1], channel_ids=ch[:, 0],
                   reference_ids=ch[:, 2], seq=np.asarray(cap.seq, np.uint64), ts_ns=np.asarray(cap.ts_ns, np.uint64),
                   unix_ts_ns=(np.asarray(cap.host_t) * 1e9).astype(np.uint64), lsb_uv=lsb_uv, lsb_source=lsb_source,
                   meta={**(meta or {}), "events": [list(e) for e in getattr(cap, "events", [])]})

    # ---------------- IO
    def write(self, path, compression="gzip", level=1) -> Path:
        import h5py

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        kw = dict(compression=compression, compression_opts=level, chunks=True) if compression else {}
        with h5py.File(path, "w") as f:
            flat = np.ascontiguousarray(self.data, dtype=np.int32).reshape(-1)
            f.create_dataset("/acquisition/ElectricalSeries", data=flat, maxshape=(None,), **kw)
            n = self.n_frames
            for name, arr in (("timestamp_ns", self.ts_ns), ("unix_timestamp_ns", self.unix_ts_ns), ("sequence_number", self.seq)):
                a = np.asarray(arr if arr is not None else np.zeros(n), dtype=np.uint64)
                f.create_dataset(f"/acquisition/{name}", data=a, maxshape=(None,), **kw)
            f.attrs["sample_rate_hz"] = float(self.fs)
            f.attrs["lsb_uv"] = float(self.lsb_uv) if self.lsb_uv else 0.0
            f.attrs["session_start_time"] = self.meta.get("started_utc", _utc_now())
            f.attrs["session_description"] = self.meta.get("description", f"nixel_test {self.meta.get('test', '')}")
            f.create_group("general/device").attrs["device_type"] = "SciFi"
            e = f.create_group("general/extracellular_ephys/electrodes")
            e.create_dataset("id", data=np.asarray(self.electrode_ids, np.uint32))
            e.create_dataset("channel_id", data=np.asarray(self.channel_ids if self.channel_ids is not None
                                                            else np.arange(self.n_channels), np.uint32))
            e.create_dataset("channel_type", data=np.zeros(self.n_channels, np.uint32))        # 0 = ELECTRODE
            if self.reference_ids is not None:
                e.create_dataset("reference_id", data=np.asarray(self.reference_ids, np.int64))
            e.attrs["id_source"] = "electrode_map"
            e.attrs["gpio_channel_id_offset"] = GPIO_CHANNEL_ID_OFFSET
            g = f.create_group("general/nixel_test")
            g.attrs["meta_json"] = json.dumps({**self.meta, "lsb_source": self.lsb_source}, default=_jsonable)
        self.path = str(path)
        return path

    @classmethod
    def read(cls, path, frames: slice | None = None) -> "Recording":
        """Read a file written by this suite OR by Science's own tools (synapsectl read / DiskWriter)."""
        import h5py

        with h5py.File(path, "r") as f:
            el = f.get("general/extracellular_ephys/electrodes")
            ids = np.asarray(el["id"]) if el is not None and "id" in el else None
            flat = f["/acquisition/ElectricalSeries"]
            width = len(ids) if ids is not None else None
            if width is None or width == 0:
                width = int(flat.attrs.get("width", 0)) or 1
                ids = np.arange(width)
            n = flat.shape[0] // width
            sl = frames or slice(0, n)
            start, stop = sl.start or 0, min(sl.stop or n, n)
            data = np.asarray(flat[start * width: stop * width]).reshape(-1, width)

            def opt(name):
                return np.asarray(f[f"/acquisition/{name}"][start:stop]) if f"/acquisition/{name}" in f else None

            meta = {}
            if "general/nixel_test" in f:
                meta = json.loads(f["general/nixel_test"].attrs["meta_json"])
            meta.setdefault("session_start_time", str(f.attrs.get("session_start_time", "")))
            meta.setdefault("description", str(f.attrs.get("session_description", "")))
            lsb = float(f.attrs.get("lsb_uv", 0.0)) or None
            return cls(data=data, fs=float(f.attrs["sample_rate_hz"]), electrode_ids=ids,
                       channel_ids=np.asarray(el["channel_id"]) if el is not None and "channel_id" in el else None,
                       reference_ids=np.asarray(el["reference_id"]) if el is not None and "reference_id" in el else None,
                       seq=opt("sequence_number"), ts_ns=opt("timestamp_ns"), unix_ts_ns=opt("unix_timestamp_ns"),
                       lsb_uv=lsb, lsb_source=meta.get("lsb_source", "device" if lsb else "unknown"), meta=meta, path=str(path))


def _jsonable(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)
