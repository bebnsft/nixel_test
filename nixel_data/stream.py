"""Streaming backend: live frames -> chunked Science-HDF5 objects -> on-disk spool -> upload with retries -> sealed set.

The same code path a bench would use to push recordings to the lake, plus an in-process uplink emulator so the
behaviour on a slow, lossy or interrupted link can be measured without touching the network setup.

    sink = make_sink("file://results/_dummy_cloud")          # dummy cloud on disk
    sink = make_sink("s3://my-bucket/prefix", endpoint_url="http://seaweed:8333")   # S3 or any S3-compatible store
    link = Link(mbps=20, latency_ms=30, fail_prob=0.02, outage=(15, 10))           # optional emulated uplink
    st = Streamer(sink, "raw/bench=b1/date=2026-11-24/<session>/stream/lan", chunk_s=10, channels=bb.channels,
                  fs=16000, spool_dir=Path("spool"), link=link)
    st.start(); rig.stream(60, st.add); st.stop_capture(); st.drain(120); st.seal(); st.verify()
    st.summary(), st.chunk_rows(), st.timeline

Object layout follows the lake plan: <prefix>/chunk_00001.h5 ... and <prefix>/_SEALED (JSON: sha256 + seq range of
every chunk), written last, so a reader can tell a complete upload from a partial one.
Timing: every t_* is seconds since start() on the host's monotonic clock; frame receive times come from the capture.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import queue
import random
import threading
import time
from pathlib import Path

import numpy as np

from .recording import Recording


# ---------------------------------------------------------------- sinks
class Sink:
    url = "?"

    def put(self, key: str, data: bytes): ...
    def get(self, key: str) -> bytes: ...

    def can_read(self) -> bool:
        return True


class FileSink(Sink):
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.url = f"file://{self.root}"

    def put(self, key, data):
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, p)                      # atomic: a reader never sees half an object

    def get(self, key):
        return (self.root / key).read_bytes()


class S3Sink(Sink):
    def __init__(self, bucket, prefix="", endpoint_url=None, region=None, profile=None):
        import boto3

        sess = boto3.Session(profile_name=profile) if profile else boto3.Session()
        self.s3 = sess.client("s3", endpoint_url=endpoint_url, region_name=region)
        self.bucket, self.prefix = bucket, prefix.strip("/")
        self.url = f"s3://{bucket}/{self.prefix}" + (f" @ {endpoint_url}" if endpoint_url else "")

    def _k(self, key):
        return f"{self.prefix}/{key}" if self.prefix else key

    def put(self, key, data):
        self.s3.put_object(Bucket=self.bucket, Key=self._k(key), Body=data)

    def get(self, key):
        return self.s3.get_object(Bucket=self.bucket, Key=self._k(key))["Body"].read()


class NullSink(Sink):
    url = "null://"

    def put(self, key, data):
        pass

    def get(self, key):
        raise IOError("null sink keeps nothing")

    def can_read(self):
        return False


def make_sink(url: str, **s3_opts) -> Sink:
    if url.startswith("file://"):
        return FileSink(url[len("file://"):])
    if url.startswith("s3://"):
        bucket, _, prefix = url[len("s3://"):].partition("/")
        return S3Sink(bucket, prefix, **{k: v for k, v in s3_opts.items() if v})
    if url.startswith("null"):
        return NullSink()
    return FileSink(url)


# ---------------------------------------------------------------- uplink emulator
class LinkDown(IOError):
    pass


class Link:
    """Shared uplink: one transfer at a time at `mbps` (None = unlimited), fixed latency per request, random request
    failures, and an outage window (start_s, duration_s) after start() during which every request fails."""

    def __init__(self, mbps=None, latency_ms=0.0, fail_prob=0.0, outage=None, seed=0):
        self.mbps, self.latency_s, self.fail_prob = mbps, (latency_ms or 0) / 1e3, fail_prob or 0.0
        self.outage = tuple(outage) if outage else None
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.t0 = time.monotonic()

    def start(self, t0=None):
        self.t0 = t0 or time.monotonic()

    def down(self):
        if not self.outage:
            return False
        t = time.monotonic() - self.t0
        return self.outage[0] <= t < self.outage[0] + self.outage[1]

    def send(self, nbytes: int, do):
        if self.latency_s:
            time.sleep(self.latency_s)
        if self.down():
            raise LinkDown("link down (emulated outage)")
        if self.fail_prob and self.rng.random() < self.fail_prob:
            raise LinkDown("request failed (emulated)")
        with self.lock:
            if self.mbps:
                end = time.monotonic() + nbytes * 8 / (self.mbps * 1e6)
                while time.monotonic() < end:
                    if self.down():
                        raise LinkDown("link dropped mid-transfer (emulated outage)")
                    time.sleep(min(0.02, max(0.0, end - time.monotonic())))
            do()


# ---------------------------------------------------------------- streamer
class Streamer:
    def __init__(self, sink: Sink, prefix: str, chunk_s: float, channels, fs: float, spool_dir, link: Link | None = None,
                 workers: int = 2, lsb_uv=None, meta: dict | None = None, compression: str | None = "gzip",
                 bits: int | None = None, backoff_s=(0.2, 2.0), max_attempts: int | None = None):
        self.sink, self.prefix, self.chunk_s, self.channels, self.fs = sink, prefix.strip("/"), chunk_s, channels, fs
        self.spool = Path(spool_dir)
        self.spool.mkdir(parents=True, exist_ok=True)
        self.link, self.n_workers, self.lsb_uv, self.meta = link, workers, lsb_uv, meta or {}
        self.compression = None if compression in (None, "none") else compression
        self.bits, self.backoff, self.max_attempts = bits, backoff_s, max_attempts
        self.q: queue.Queue = queue.Queue()
        self.chunks: list[dict] = []
        self.timeline: list[tuple[float, float, int]] = []          # (t, spool MB, queued chunks)
        self._buf, self._lock, self._stop = [], threading.Lock(), threading.Event()
        self._seq_all: list[np.ndarray] = []
        self._frames_in_buf = 0
        self._threads: list[threading.Thread] = []
        self.t_stop = self.drain_s = None
        self.sealed = False

    # -- lifecycle --
    def start(self):
        self.t0, self.wall0 = time.monotonic(), time.time()
        if self.link:
            self.link.start(self.t0)
        for i in range(self.n_workers):
            th = threading.Thread(target=self._worker, name=f"upload-{i}", daemon=True)
            th.start()
            self._threads.append(th)
        th = threading.Thread(target=self._monitor, daemon=True)
        th.start()
        self._mon = th
        return self

    def now(self):
        return time.monotonic() - self.t0

    def add(self, cap):
        """Capture block from rig.stream(). Closes a chunk whenever chunk_s worth of frames is buffered."""
        if len(cap.seq) == 0:
            return
        self._buf.append(cap)
        self._seq_all.append(np.asarray(cap.seq, np.int64))
        self._frames_in_buf += len(cap.seq)
        if self._frames_in_buf >= self.chunk_s * self.fs:
            self._close_chunk()

    def stop_capture(self):
        if self._buf:
            self._close_chunk()
        self.t_stop = self.now()

    def drain(self, timeout_s=120.0) -> bool:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            with self._lock:
                pending = [c for c in self.chunks if c["t_acked_s"] is None and not c.get("gave_up")]
            if not pending:
                break
            time.sleep(0.05)
        self.drain_s = self.now() - (self.t_stop or self.now())
        self._stop.set()
        self._mon.join(1)
        size = sum(f.stat().st_size for f in self.spool.glob("chunk_*.h5") if f.exists())
        self.timeline.append((self.now(), size / 1e6, sum(1 for c in self.chunks if c["t_acked_s"] is None)))
        for _ in self._threads:
            self.q.put(None)
        for th in self._threads:
            th.join(2)
        with self._lock:
            return all(c["t_acked_s"] is not None for c in self.chunks)

    def seal(self) -> bool:
        """Write _SEALED (checksums + seq ranges) once every chunk is acknowledged."""
        ok_chunks = [c for c in self.chunks if c["ok"]]
        if len(ok_chunks) != len(self.chunks):
            return False
        doc = {"sealed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "prefix": self.prefix,
               "meta": self.meta, "chunks": [{k: c[k] for k in ("object_key", "sha256", "bytes_written", "seq_first", "seq_last", "n_frames")}
                                             for c in self.chunks]}
        data = json.dumps(doc, indent=1, default=str).encode()
        for attempt in range(20):
            try:
                self._send(f"{self.prefix}/_SEALED", data)
                self.sealed = True
                break
            except Exception:
                time.sleep(min(self.backoff[1], self.backoff[0] * 2 ** attempt))
        return self.sealed

    def verify(self) -> int:
        """Read every chunk back and compare sha256. Returns number verified."""
        if not self.sink.can_read():
            return 0
        n = 0
        for c in self.chunks:
            if not c["ok"]:
                continue
            try:
                c["verified"] = hashlib.sha256(self.sink.get(c["object_key"])).hexdigest() == c["sha256"]
            except Exception as e:
                c["verified"], c["message"] = False, f"read-back failed: {e}"
            n += bool(c["verified"])
        return n

    # -- internals --
    def _close_chunk(self):
        caps, self._buf, self._frames_in_buf = self._buf, [], 0
        data = np.concatenate([c.data for c in caps]) if caps[0].data.size else np.zeros((0, len(self.channels)), np.int32)
        seq = np.concatenate([c.seq for c in caps])
        ts = np.concatenate([c.ts_ns for c in caps])
        ht = np.concatenate([c.host_t for c in caps])
        idx = len(self.chunks) + 1
        ch = np.asarray(self.channels, np.int64).reshape(-1, 3)
        rec = Recording(data=data.astype(np.int32, copy=False), fs=self.fs, electrode_ids=ch[:, 1], channel_ids=ch[:, 0],
                        reference_ids=ch[:, 2], seq=seq.astype(np.uint64), ts_ns=ts.astype(np.uint64),
                        unix_ts_ns=(ht * 1e9).astype(np.uint64), lsb_uv=self.lsb_uv, lsb_source="device" if self.lsb_uv else "unknown",
                        meta={**self.meta, "chunk": idx, "test": "stream"})
        path = self.spool / f"chunk_{idx:05d}.h5"
        t_enc = time.perf_counter()
        rec.write(path, compression=self.compression, level=1)
        encode_ms = (time.perf_counter() - t_enc) * 1e3
        blob = path.read_bytes()
        bits = self.bits or 32
        c = {"chunk": idx, "object_key": f"{self.prefix}/chunk_{idx:05d}.h5", "path": str(path), "n_frames": int(len(seq)),
             "seq_first": int(seq[0]), "seq_last": int(seq[-1]), "t_first_frame_s": float(ht[0] - self.wall0),
             "t_last_frame_s": float(ht[-1] - self.wall0), "t_closed_s": self.now(), "t_upload_start_s": None, "t_acked_s": None,
             "bytes_raw": int(data.shape[0] * data.shape[1] * bits / 8), "bytes_written": len(blob), "encode_ms": encode_ms,
             "upload_ms": None, "attempts": 0, "ok": False, "sha256": hashlib.sha256(blob).hexdigest(), "verified": None, "message": ""}
        with self._lock:
            self.chunks.append(c)
        self.q.put(c)

    def _send(self, key, blob):
        if self.link:
            self.link.send(len(blob), lambda: self.sink.put(key, blob))
        else:
            self.sink.put(key, blob)

    def _worker(self):
        while True:
            c = self.q.get()
            if c is None:
                return
            blob = Path(c["path"]).read_bytes()
            while True:
                c["attempts"] += 1
                t = self.now()
                if c["t_upload_start_s"] is None:
                    c["t_upload_start_s"] = t
                try:
                    self._send(c["object_key"], blob)
                    c["t_acked_s"] = self.now()
                    c["upload_ms"] = (c["t_acked_s"] - t) * 1e3
                    c["ok"] = True
                    Path(c["path"]).unlink(missing_ok=True)          # spool frees only after the store acknowledged
                    break
                except Exception as e:
                    c["message"] = str(e)[:200]
                    if (self.max_attempts and c["attempts"] >= self.max_attempts) or (self._stop.is_set()):
                        c["gave_up"] = True
                        break
                    time.sleep(min(self.backoff[1], self.backoff[0] * 2 ** min(c["attempts"] - 1, 6)))

    def _monitor(self):
        while not self._stop.is_set():
            size = sum(f.stat().st_size for f in self.spool.glob("chunk_*.h5") if f.exists())
            with self._lock:
                pend = sum(1 for c in self.chunks if c["t_acked_s"] is None)
            self.timeline.append((self.now(), size / 1e6, pend))
            time.sleep(0.1)

    # -- results --
    def chunk_rows(self) -> list[dict]:
        out = []
        for c in self.chunks:
            r = {k: c[k] for k in ("chunk", "object_key", "n_frames", "seq_first", "seq_last", "t_first_frame_s", "t_closed_s",
                                   "t_upload_start_s", "t_acked_s", "bytes_raw", "bytes_written", "encode_ms", "upload_ms",
                                   "attempts", "ok", "sha256", "verified", "message")}
            r["lag_s"] = (c["t_acked_s"] - c["t_last_frame_s"]) if c["t_acked_s"] is not None else None
            out.append(r)
        return out

    def summary(self, payload_mbps: float, duration_s: float) -> dict:
        seq = np.concatenate(self._seq_all) if self._seq_all else np.zeros(0, np.int64)
        frames = int(len(seq))
        expected = int(seq.max() - seq.min() + 1) if frames else 0
        d = np.diff(np.sort(seq)) if frames > 1 else np.zeros(0)
        ok = [c for c in self.chunks if c["ok"]]
        lags = np.array([c["t_acked_s"] - c["t_last_frame_s"] for c in ok]) if ok else np.array([np.nan])
        written = sum(c["bytes_written"] for c in self.chunks)
        raw = sum(c["bytes_raw"] for c in self.chunks)
        up_span = (max(c["t_acked_s"] for c in ok) - min(c["t_upload_start_s"] for c in ok)) if ok else np.nan
        return {"frames": frames, "missing_frames": expected - frames, "gap_events": int(np.sum(d > 1)),
                "loss_frac": (expected - frames) / expected if expected else np.nan, "chunks": len(self.chunks),
                "chunks_failed": len(self.chunks) - len(ok),
                "chunks_verified": sum(1 for c in self.chunks if c.get("verified")),
                "written_mbps": written * 8 / duration_s / 1e6 if duration_s else np.nan,
                "compression_ratio": raw / written if written else np.nan,
                "upload_mbps": sum(c["bytes_written"] for c in ok) * 8 / up_span / 1e6 if ok and up_span > 0 else np.nan,
                "lag_p50_s": float(np.nanpercentile(lags, 50)), "lag_p95_s": float(np.nanpercentile(lags, 95)),
                "lag_max_s": float(np.nanmax(lags)), "spool_max_mb": max((t[1] for t in self.timeline), default=0.0),
                "drain_s": self.drain_s, "encode_cpu_frac": sum(c["encode_ms"] for c in self.chunks) / 1e3 / duration_s,
                "sealed": self.sealed, "payload_mbps": payload_mbps}
