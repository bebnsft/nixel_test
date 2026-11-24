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


class Rig:
    """Interface the tests use. SynapseRig = real hardware, sim.SimRig = dry run."""
    regs = None
    peripheral_id = None
    cfg = None
    log = print

    def info(self) -> dict: ...
    def configure(self, cfg: BBConfig) -> tuple[bool, str, dict]: ...
    def start(self) -> bool: ...
    def stop(self) -> bool: ...
    def state(self) -> str: ...
    def capture(self, seconds: float, hook=None, keep_data=True) -> Capture: ...
    def impedance(self, electrode_ids: list[int]): ...
    def self_test(self) -> dict: ...
    def settings_schema(self) -> list[dict]: ...
    def taps(self) -> list[dict]: ...
    def close(self): ...

    def wait_running(self, timeout_s: float = 10.0, poll_s: float = 0.25) -> bool:
        """Poll until the device reports kRunning (the SciFi can take a moment after start)."""
        t0 = time.time()
        while True:
            if self.state() == "kRunning":
                return True
            if time.time() - t0 >= timeout_s:
                return False
            time.sleep(poll_s)

    def ensure_running(self, bb: BBConfig | None = None, timeout_s: float = 10.0) -> bool:
        """Toggle the device back on if something (probe, a stop, a reset) left it stopped.
        Uses `bb`, else the last accepted config. Returns True once the device is kRunning."""
        if self.state() == "kRunning" and (bb is None or bb == self.cfg):
            return True
        cfg = bb or self.cfg
        if cfg is None:
            return False
        if self.cfg != cfg or self.state() not in ("kStopped", "kRunning"):
            ok, msg, _ = self.configure(cfg)
            if not ok:
                self.log(f"ensure_running: configure rejected: {msg}")
                return False
        for attempt in range(2):
            if self.start() and self.wait_running(timeout_s):
                if attempt:
                    self.log("ensure_running: device came up on retry")
                return True
            ok, msg, _ = self.configure(cfg)        # retry once from a fresh configure
            if not ok:
                self.log(f"ensure_running: re-configure rejected: {msg}")
                return False
        self.log(f"ensure_running: device state {self.state()} after start")
        return False


class SynapseRig(Rig):
    def __init__(self, uri: str, rcfg: dict, regs_cfg: dict, log=print):
        import synapse as syn

        from .regs import make_port

        self.syn, self.uri, self.rcfg, self.log = syn, uri, rcfg, log
        self.dev = syn.Device(uri, raise_rpc_errors=False)
        inf = self.dev.info()
        if inf is None:
            raise ConnectionError(f"No response from Synapse device at {uri}")
        self.peripheral_id = rcfg.get("peripheral_id") or self._find_peripheral(inf)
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
        from synapse.api.datatype_pb2 import BroadbandFrame
        from synapse.client.taps import Tap

        if not self.ensure_running():
            raise RuntimeError(f"device not running (state {self.state()}) and could not be restarted")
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
        n = len(frames)
        seq, ts, ht, lens, rows = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n), np.zeros(n, int), []
        fs = 0.0
        for i, (t, raw) in enumerate(frames):
            f = BroadbandFrame.FromString(raw)
            seq[i], ts[i], ht[i], lens[i] = f.sequence_number, f.timestamp_ns, t, len(f.frame_data)
            fs = f.sample_rate_hz or fs
            if keep_data:
                rows.append(np.asarray(f.frame_data, np.int32))
        width = int(np.bincount(lens).argmax()) if n else 0
        data = (np.stack([r if len(r) == width else np.full(width, np.iinfo(np.int32).min, np.int32) for r in rows])
                if keep_data and n else np.zeros((0, width), np.int32))
        return Capture(data, seq, ts, ht, fs or (self.cfg.sample_rate_hz if self.cfg else 0), lens, events, seconds)

    # -- queries --
    def _query(self, **kw):
        from synapse.api.query_pb2 import QueryRequest

        return self.dev.query(QueryRequest(**kw))

    def impedance(self, electrode_ids):
        """Yields (electrode_id, magnitude_ohm, phase_deg, ok, message) as results stream in."""
        from synapse.api.query_pb2 import ImpedanceQuery, QueryRequest, StreamQueryRequest

        req = StreamQueryRequest(request=QueryRequest(
            query_type=QueryRequest.kImpedance,
            impedance_query=ImpedanceQuery(peripheral_id=self.peripheral_id, electrode_ids=list(electrode_ids))))
        for r in self.dev.stream_query(req):
            ok = r.code == 0
            for m in r.impedance.measurements:
                yield m.electrode_id, m.magnitude, m.phase, ok, r.message
            if not ok and not r.impedance.measurements:
                for e in electrode_ids:
                    yield e, float("nan"), float("nan"), False, r.message or "query failed"
                return

    def self_test(self):
        from synapse.api.query_pb2 import QueryRequest, SelfTestQuery

        r = self._query(query_type=QueryRequest.kSelfTest, self_test_query=SelfTestQuery(peripheral_id=self.peripheral_id))
        if r is None:
            return {"ok": False, "tests": [], "message": "no response"}
        s = r.self_test_response
        return {"ok": bool(s.all_passed), "message": r.status.message,
                "tests": [{"name": t.test_name, "passed": t.passed, "report": t.test_report, "data": list(t.test_data)}
                          for t in s.tests]}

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
