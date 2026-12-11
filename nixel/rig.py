"""The SciFi 2 + NYX1 rig as seen by the tests, over the real Synapse API (science-synapse 2.10.x).

API used (verified against the package source):
  syn.Device(uri): info(), configure(Config), configure_with_status(), start(), stop(), query(QueryRequest),
                   stream_query(StreamQueryRequest), update_device_settings()
  synapse.client.taps.Tap(uri): list_taps(), connect(name), read(timeout_ms) -> bytes
  synapse.api.datatype_pb2.BroadbandFrame: timestamp_ns, sequence_number, frame_data (sint32[]), sample_rate_hz,
                   channel_ranges, unix_timestamp_ns
  QueryRequest types: kImpedance, kSample, kSelfTest, kListTaps, kGetSettings
  synapse.client.settings: get_all_settings / get_available_settings / set_setting
NOTE: synapse.Config keeps `nodes`/`connections` as class attributes; we reset them per instance.
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class BBConfig:
    gain: float
    sample_rate_hz: int
    bit_width: int
    low_cutoff_hz: float
    high_cutoff_hz: float
    channels: tuple = ()        # ((id, electrode_id, reference_id), ...)

    @property
    def n_channels(self):
        return len(self.channels)

    def key(self) -> str:
        return (f"G{self.gain:g}_fs{self.sample_rate_hz}_b{self.bit_width}_"
                f"bp{self.low_cutoff_hz:g}-{self.high_cutoff_hz:g}_n{self.n_channels}")

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("channels")
        d["n_channels"] = self.n_channels
        return d


@dataclass
class Capture:
    data: np.ndarray            # (n_frames, n_channels) int
    seq: np.ndarray             # (n_frames,)
    ts_ns: np.ndarray           # device timestamps
    host_t: np.ndarray          # host receive times (s)
    fs: float
    frame_lengths: np.ndarray
    events: list = field(default_factory=list)   # (host_t, label) from hooks
    wall_s: float = 0.0


def channels_for(scheme: str, layout, ref_electrode: int | None = None, subset=None) -> tuple:
    if scheme == "pairs":
        pairs = layout.pairs()
        if subset is not None:
            pairs = pairs[:subset]
        return tuple((i, e, r) for i, (e, r) in enumerate(pairs))
    if scheme == "single_ended":
        ids = layout.all_ids()[: subset or None]
        return tuple((i, e, ref_electrode) for i, e in enumerate(ids))
    if scheme == "same_electrode":              # both inputs on one electrode -> differential input ~ 0
        pairs = layout.pairs()[: subset or None]
        return tuple((i, e, e) for i, (e, _) in enumerate(pairs))
    raise ValueError(scheme)


def decode_frames(frames, keep_data=True, default_width=0, default_fs=0.0):
    """(host_t, raw BroadbandFrame bytes) list -> arrays. Module-level so it can run in a worker process."""
    from synapse.api.datatype_pb2 import BroadbandFrame

    n = len(frames)
    seq, ts, ht, lens, rows = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n), np.zeros(n, int), []
    fs = 0.0
    for i, (t, raw) in enumerate(frames):
        f = BroadbandFrame.FromString(raw)
        seq[i], ts[i], ht[i], lens[i] = f.sequence_number, f.timestamp_ns, t, len(f.frame_data)
        fs = f.sample_rate_hz or fs
        if keep_data:
            rows.append(np.asarray(f.frame_data, np.int32))
    width = int(np.bincount(lens).argmax()) if n else default_width
    data = (np.stack([r if len(r) == width else np.full(width, np.iinfo(np.int32).min, np.int32) for r in rows])
            if keep_data and n else np.zeros((0, width), np.int32))
    return data, seq, ts, ht, fs or default_fs, lens


def _tap_reader_proc(uri, tap_name, q, stop_evt, block_s):
    """Child process: read raw frames off the tap and ship them in batches. Its own interpreter, so nothing the parent
    does (decode, encode, upload) can starve it of the GIL; ZMQ's receive buffer only holds ~1000 frames (33 ms at
    30 kHz), so a reader thread that waits on the GIL loses frames."""
    from synapse.client.taps import Tap

    tap = Tap(uri)
    ok = tap.connect(tap_name)
    q.put(("ok", bool(ok)))
    if not ok:
        return
    batch, last = [], time.time()
    try:
        while not stop_evt.is_set():
            raw = tap.read(timeout_ms=50)
            if raw:
                batch.append((time.time(), raw))
            if batch and time.time() - last >= block_s:
                q.put(("frames", batch))
                batch, last = [], time.time()
        if batch:
            q.put(("frames", batch))
    finally:
        tap.disconnect()
        q.put(("done", None))


class Rig:
    """Interface the tests use. SynapseRig = real hardware, sim.SimRig = dry run."""
    regs = None
    peripheral_id = None

    def info(self) -> dict: ...
    def configure(self, cfg: BBConfig) -> tuple[bool, str, dict]: ...
    def start(self) -> bool: ...
    def stop(self) -> bool: ...
    def state(self) -> str: ...
    def capture(self, seconds: float, hook=None, keep_data=True) -> Capture: ...
    def stream(self, seconds: float, on_block, block_s: float = 0.25): ...
    def impedance(self, electrode_ids: list[int]): ...
    def self_test(self) -> dict: ...
    def applied_lna(self, since_s: float) -> dict | None:
        """What the firmware really applied at the last start (gain, corners), or None if unknown."""
        return None
    def recent_logs(self, since_s: float) -> list[tuple[int, str]] | None:
        """(timestamp_ns, message) of the device's own log lines from the last since_s seconds; None if unavailable."""
        return None
    def settings_schema(self) -> list[dict]: ...
    def taps(self) -> list[dict]: ...
    def close(self): ...


class UnreachableRig(Rig):
    """Stand-in when the SciFi can't be opened, so `triage` can still record why."""

    def __init__(self, uri, err):
        from .regs import NullPort

        self.uri, self.err, self.regs = uri, err, NullPort()

    def info(self):
        return {}

    def stop(self):
        return False

    def close(self):
        pass


class SynapseRig(Rig):
    def __init__(self, uri: str, rcfg: dict, regs_cfg: dict, log=print):
        import synapse as syn

        from .regs import make_port

        self.syn, self.uri, self.rcfg, self.log = syn, uri, rcfg, log
        self.dev = syn.Device(uri, raise_rpc_errors=False)
        inf = self.dev.info()
        if inf is None:
            raise ConnectionError(f"No response from Synapse device at {uri}")
        self.peripheral_error = None
        try:
            self.peripheral_id = rcfg.get("peripheral_id") or self._find_peripheral(inf)
        except RuntimeError as e:              # SciFi answers but doesn't list the NYX1: keep going so triage can say so
            self.peripheral_id, self.peripheral_error = None, str(e)
        self.regs = make_port(regs_cfg, self.dev)
        self.cfg: BBConfig | None = None

    def _find_peripheral(self, inf):
        want = [s.lower() for s in self.rcfg.get("peripheral_name_contains", ["nyx", "nixel"])]
        bb = [p for p in inf.peripherals if p.type == 1]           # kBroadbandSource
        for p in bb:
            if any(w in (p.name + p.vendor).lower() for w in want):
                return p.peripheral_id
        if len(bb) == 1:
            return bb[0].peripheral_id
        raise RuntimeError(f"Can't pick the NYX1 peripheral from {[(p.name, p.peripheral_id) for p in bb]}; set "
                           "synapse.peripheral_id in config.yaml")

    # -- device --
    def info(self) -> dict:
        from google.protobuf.json_format import MessageToDict

        inf = self.dev.info()
        return MessageToDict(inf, preserving_proto_field_name=True) if inf is not None else {}

    def device_lsb_uv(self) -> float | None:
        """Input-referred µV per code the firmware reports for the running broadband node (what synapsectl writes as lsb_uv)."""
        from synapse.api.node_pb2 import NodeType

        inf = self.dev.info()
        for n in (inf.status.signal_chain.nodes if inf else []):
            if n.type == NodeType.kBroadbandSource:
                v = n.broadband_source.status.electrode.lsb_uV
                return float(v) if v else None
        return None

    def state(self) -> str:
        inf = self.dev.info()
        if inf is None:
            return "unreachable"
        from synapse.api.status_pb2 import DeviceState

        return DeviceState.Name(inf.status.state)

    def _readback(self) -> dict:
        inf = self.dev.info()
        for n in (inf.configuration.nodes if inf else []):
            if n.HasField("broadband_source"):
                b = n.broadband_source
                e = b.signal.electrode
                return {"gain": b.gain, "sample_rate_hz": b.sample_rate_hz, "bit_width": b.bit_width,
                        "low_cutoff_hz": e.low_cutoff_hz, "high_cutoff_hz": e.high_cutoff_hz,
                        "n_channels": len(e.channels), "peripheral_id": b.peripheral_id}
        return {}

    def configure(self, cfg: BBConfig):
        syn = self.syn
        if self.state() == "kRunning":
            self.dev.stop()
        chans = [syn.Channel(id=i, electrode_id=e, reference_id=r) for i, e, r in cfg.channels]
        node = syn.BroadbandSource(peripheral_id=self.peripheral_id, sample_rate_hz=int(cfg.sample_rate_hz),
                                   bit_width=int(cfg.bit_width), gain=float(cfg.gain),
                                   signal=syn.SignalConfig(electrode=syn.ElectrodeConfig(
                                       channels=chans, low_cutoff_hz=float(cfg.low_cutoff_hz),
                                       high_cutoff_hz=float(cfg.high_cutoff_hz))))
        c = syn.Config()
        c.nodes, c.connections = [], []          # class-level lists in synapse.Config — reset
        c.add_node(node)
        st = self.dev.configure_with_status(c)
        ok = st is not None and st.code == 0
        self.cfg = cfg if ok else None
        return ok, (st.message if st is not None else "no response"), self._readback()

    def start(self):
        st = self.dev.start_with_status()
        return st is not None and st.code == 0

    def recent_logs(self, since_s: float):
        r = self.dev.get_logs(log_level="INFO", since_ms=int(since_s * 1000))
        if r is None:
            return None
        return [(int(getattr(e, "timestamp_ns", 0)), e.message) for e in r.entries]

    def applied_lna(self, since_s: float):
        """Parse the firmware's own START log line, e.g.
        'Nixel512 LNA Corners: 57.00 - 4365.00. LNA gain: 200.00 VpV'. The configure read-back only echoes the
        request; on firmware 3164583911 the requested gain is ignored (always 200 V/V), so this is the real value."""
        import re

        r = self.dev.get_logs(log_level="INFO", since_ms=int(since_s * 1000) + 1000)
        if r is None:
            return None
        pat = re.compile(r"LNA Corners: ([\d.]+) - ([\d.]+)\. LNA gain: ([\d.]+) VpV")
        last = None
        for e in r.entries:
            m = pat.search(e.message)
            if m:
                last = m
        if last is None:
            return None
        return {"lna_low_applied_hz": float(last.group(1)), "lna_high_applied_hz": float(last.group(2)),
                "lna_gain_applied": float(last.group(3))}

    def stop(self):
        st = self.dev.stop_with_status()
        return st is not None and st.code == 0

    # -- data --
    def taps(self):
        from synapse.client.taps import Tap

        return [{"name": t.name, "endpoint": t.endpoint, "message_type": t.message_type, "tap_type": t.tap_type}
                for t in Tap(self.uri).list_taps()]

    def _broadband_tap(self):
        name = self.rcfg.get("tap_name")
        if name:
            return name
        for t in self.taps():
            if "BroadbandFrame" in t["message_type"] or "broadband" in t["name"].lower():
                return t["name"]
        raise RuntimeError("No broadband tap found (is the device configured and started?)")

    def capture(self, seconds, hook=None, keep_data=True) -> Capture:
        """Read BroadbandFrames for `seconds`. A reader thread drains the tap so ZMQ never backs up;
        `hook(t_elapsed)` runs in the calling thread (e.g. to step a test DAC) and may return a label."""
        from synapse.client.taps import Tap

        tap = Tap(self.uri)
        if not tap.connect(self._broadband_tap()):
            raise RuntimeError("tap connect failed")
        frames, stop = [], threading.Event()

        def reader():
            while not stop.is_set():
                raw = tap.read(timeout_ms=200)
                if raw:
                    frames.append((time.time(), raw))

        th = threading.Thread(target=reader, daemon=True)
        t0 = time.time()
        th.start()
        events = []
        while time.time() - t0 < seconds:
            if hook:
                lab = hook(time.time() - t0)
                if lab:
                    events.append((time.time(), lab))
            time.sleep(0.002)
        stop.set()
        th.join(2)
        tap.disconnect()
        return self._decode(frames, keep_data, events, seconds)

    def _decode(self, frames, keep_data=True, events=(), wall_s=0.0) -> Capture:
        data, seq, ts, ht, fs, lens = decode_frames(frames, keep_data, self.cfg.n_channels if self.cfg else 0,
                                                    self.cfg.sample_rate_hz if self.cfg else 0.0)
        return Capture(data, seq, ts, ht, fs, lens, list(events), wall_s)

    def stream(self, seconds, on_block, block_s=0.25):
        """Continuous capture for streaming: a child process reads the tap, this process decodes and calls
        on_block(Capture) (chunking, encoding, spooling, uploading all happen here). Measured against Synapse's simulator
        at 30 kHz x 32 ch on 2 cores: a reader *thread* lost 0.2-0.8 % of frames whenever this process was busy;
        the reader process loses none."""
        import multiprocessing as mp
        import queue as _q

        ctx = mp.get_context("spawn")
        q, stop = ctx.Queue(), ctx.Event()
        proc = ctx.Process(target=_tap_reader_proc, args=(self.uri, self._broadband_tap(), q, stop, block_s), daemon=True)
        proc.start()
        kind, ok = q.get(timeout=30)
        if not ok:
            raise RuntimeError("tap connect failed")
        w, fs0 = (self.cfg.n_channels, self.cfg.sample_rate_hz) if self.cfg else (0, 0.0)

        def handle(batch):
            data, seq, ts, ht, fs, lens = decode_frames(batch, True, w, fs0)
            on_block(Capture(data, seq, ts, ht, fs, lens, [], block_s))

        t0 = time.time()
        try:
            while time.time() - t0 < seconds:
                try:
                    kind, batch = q.get(timeout=0.5)
                except _q.Empty:
                    continue
                if kind == "frames":
                    handle(batch)
        finally:
            stop.set()
            end = time.time() + 15
            while time.time() < end:
                try:
                    kind, batch = q.get(timeout=1)
                except _q.Empty:
                    continue
                if kind == "frames":
                    handle(batch)
                elif kind == "done":
                    break
            proc.join(5)

    # -- queries --
    def _query(self, **kw):
        from synapse.api.query_pb2 import QueryRequest

        return self.dev.query(QueryRequest(**kw))

    def _stream(self, req, timeout=None):
        """Yield StreamQuery responses and always cancel the call afterwards. The SciFi runs one query at a time;
        an abandoned stream keeps it busy (next query: kQueryFailed 7, then kFailedPrecondition 3)."""
        from synapse.api.query_pb2 import StreamQueryResponse
        from synapse.api.status_pb2 import StatusCode
        import grpc

        call = self.dev.rpc.StreamQuery(req, timeout=timeout)
        try:
            for r in call:
                yield r
        except grpc.RpcError as e:
            yield StreamQueryResponse(code=StatusCode.kQueryFailed, message=f"{e.code().name}: {e.details()}")
        finally:
            call.cancel()

    def impedance(self, electrode_ids):
        """Yields (electrode_id, magnitude_ohm, phase_deg, ok, message) as results stream in."""
        from synapse.api.query_pb2 import ImpedanceQuery, QueryRequest, StreamQueryRequest

        req = StreamQueryRequest(request=QueryRequest(
            query_type=QueryRequest.kImpedance,
            impedance_query=ImpedanceQuery(peripheral_id=self.peripheral_id, electrode_ids=list(electrode_ids))))
        for r in self._stream(req):
            ok = r.code == 0
            for m in r.impedance.measurements:
                yield m.electrode_id, m.magnitude, m.phase, ok, r.message
            if not ok and not r.impedance.measurements:
                for e in electrode_ids:
                    yield e, float("nan"), float("nan"), False, r.message or "query failed"
                return

    def self_test(self, timeout_s=900):
        """Slow on the real NYX1: the firmware walks one nixel at a time (~1.3 s each, ~5.5 min for 256)."""
        from synapse.api.query_pb2 import QueryRequest, SelfTestQuery, StreamQueryRequest

        # Self-test is a streaming query (as in `synapsectl query`); the unary Query() is refused (code 3).
        # Nixel512Peripheral: "Cannot run self test while recording is active" -> configure, self-test, then start
        if self.state() == "kRunning":
            return {"ok": None, "skipped": True, "tests": [], "message": "skipped: device recording (stop first)"}
        req = StreamQueryRequest(request=QueryRequest(
            query_type=QueryRequest.kSelfTest, self_test_query=SelfTestQuery(peripheral_id=self.peripheral_id)))
        tests, all_passed, msgs = [], True, []
        for r in self._stream(req, timeout=timeout_s):
            if not r:
                break
            if r.code != 0:
                return {"ok": False, "tests": tests, "message": f"error {r.code}: {r.message} (state {self.state()})"}
            if r.message:
                msgs.append(r.message)
            if r.HasField("self_test"):
                all_passed &= bool(r.self_test.all_passed)
                tests += [{"name": t.test_name, "passed": t.passed, "report": t.test_report, "data": list(t.test_data)}
                          for t in r.self_test.tests]
        if not tests:
            return {"ok": False, "tests": [], "message": "; ".join(msgs) or "no self-test results streamed"}
        return {"ok": all_passed and all(t["passed"] for t in tests), "message": "; ".join(msgs), "tests": tests}

    def settings_schema(self):
        from synapse.api.device_pb2 import SettingDescriptor
        from synapse.client import settings as S

        try:
            _, values, schema = S._query_settings(self.dev)
            vals = S.get_all_settings(self.dev)
            return [{"name": d.name, "kind": SettingDescriptor.Kind.Name(d.kind), "description": d.description,
                     "value": vals.get(d.name)} for d in schema]
        except Exception as e:
            return [{"error": str(e)}]

    def close(self):
        try:
            self.dev.stop()
        except Exception:
            pass
