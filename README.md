# Nixel test suite: NYX1-512 on SciFi 2, self-contained

Measures **power, noise, throughput, impedance, offsets, spurs/PSD, crosstalk and correlation, frequency response and
linearity** of the NYX1-512 using only the SciFi 2 (Synapse API) and an inline USB-C power meter, plus a **streaming
backend** test (SciFi → chunks → emulated uplink → dummy cloud) and a **triage** walk for when nothing streams.
No signal generator, no scope, no access to the chip's inputs.
Bench setup: **SETUP.md**.

```bash
pip install -r requirements.txt
python run.py all --sim --yes          # dry run on a simulated SciFi + NYX1 (~40 s)
python run.py probe                    # first thing on the real rig
python run.py noise throughput
python run.py power                    # prompts you for meter readings
python run.py impedance --medium PBS
python run.py offsets spurs crosstalk  # Synapse tier
python run.py freqresp linearity       # best with register access
python run.py triage                   # when nothing streams: which link breaks first
python run.py stream                   # dummy-cloud upload test; add --source synthetic to run it with no chip
```

Each `run.py` call makes one **session** folder: `manifest.json`, raw recordings in Science's HDF5 format,
Parquet tables, and human reports. The data layer is the `nixel_data` package, specified in **DATA.md**:

```python
from nixel_data import load, query
load("results", "noise_channel")            # every session, typed
query("results", "SELECT gain_rb, median(vrms_full_uv) FROM noise_channel GROUP BY 1")
```
`python -m nixel_data --help` gives sessions, tables, load, query, to-nwb, and noise on any Science recording.
Install as a package with `pip install -e ".[all]"`; run the tests with `pytest -q` (18 tests).
Rehearse a broken chip: `python run.py triage --sim --sim-fault no_frames` (or `flat`, `no_peripheral`).

## Each test has three tiers, depending on what the firmware exposes

`probe` decides the tier and writes `results/capabilities_latest.json`.

| Test | Synapse only | + same-electrode referencing accepted | + raw register access |
|---|---|---|---|
| **Power** | KWS readings, A-B-A sweeps of gain, cutoffs, mode and channel count; absolute vs "stopped" (chip reset state) | — | **chip-off floor** (host clock still running) and a **block-by-block ladder**: bandgap, DACs, ramp, nixels, ADC, serializers + bridge traffic |
| **Noise** | electrode + medium + amp (**as-is**, labelled); gain from the device-reported `lsb_uV` (or nominal) | **amplifier-only** noise (both LNA inputs on one electrode) | **on-chip input short** (LNA inputs to substrate) + **measured gain** per channel from the internal test DAC (vDAC7 steps through the test bus) |
| **Throughput** | sequence gaps, duplicates, timestamp rate and jitter, stalls vs payload Mbps; SciFi self-test | — | **known-data tests**: fixed 0x2301 and incrementing patterns from the chip's serializers, every sample checked |
| **Impedance** | all 512 electrodes via Synapse's impedance query, per panel, repeats, retries, QC map (open/short/leaky/outlier/unstable) | — | — |
| **Offsets** | settled DC offset per channel at every gain → map, headroom, ping-pong map, **constant vs gain-scaling split**; doubles as dead-chip triage | quieter input | on-chip short |
| **Spurs / PSD** | high-res spectrum: log-binned PSD (median, 5–95 %) + **tones** with amplitude, prevalence, common-mode share, family (mains, fs/n); optional conditions (power source) as a PSRR proxy | quieter input | on-chip short |
| **Crosstalk** | **correlation**: r matrix, common-mode share, PC1, neighbour vs panel structure, common-mode spectrum | quieter input | **test-DAC crosstalk** both ways (LFP → spike, spike → LFP), lock-in per victim, with floor |
| **Freq. response** | **LP corner from the noise shape** per channel (filter model fit) | quieter input | **step method**: HP from decay, LP and \|H(f)\| from the averaged step |
| **Linearity** | — | — | **transfer curve** per channel: gain, INL % FS, compression, clipping point |
| **Triage** | reachable → peripheral → self-test → configure → start → tap → frames → data alive → smallest config → meter vs history | — | — |
| **Stream** | control capture, then per scenario (LAN, slow uplink, outage, flaky): loss *while uploading*, written vs uploaded Mbps, chunk lag, spool, drain, sha256 read-back, `_SEALED` | — | — |

Everything chip-specific (registers, field encodings, start sequences, chip-off order) is in `nixel/nyx1.py`,
taken from the NYX1-512 datasheet v1.5.

## How the hard parts work

- **Power without a chip-only rail:** the board is LDOs + bridge + chip, so meter ΔI ≈ chip ΔI. Gain and cutoffs
  change only the 2.5 V analog rails → chip power is exact (2.5 V × ΔI). Mode and channel count mix rails → reported
  as a 1.2–2.5 V range. The serializer step also restarts bridge traffic, so it's reported as one lumped term.
- **Detection limit:** set by the display resolution and the baseline-to-baseline scatter. Deltas below it are greyed
  out, not fitted.
- **Gain cal on-chip:** vDAC7 is stepped against vDAC8 (540 µV/code) while streaming. Edges are found in the data
  itself, so host timing jitter doesn't matter. Step heights are droop-corrected for the HP corner. In simulation it
  recovers the true gain within ±1 %.
- **Ping-pong offset** (dual S/H) is removed per channel before any spectrum and reported in `noise.csv`.

## Streaming backend (`nixel_data.stream`)

The same code a bench would use to push recordings to the lake: frames → chunked Science-HDF5 objects → on-disk spool
→ upload with retries → `_SEALED` (sha256 of every chunk) written last. Sinks: `file://` (a folder as the cloud),
`s3://bucket/prefix` (AWS, or SeaweedFS etc. via `stream.s3.endpoint_url`; `pip install boto3`), `null://`.
The uplink is emulated in-process (bandwidth, latency, failures, outage window), so no network setup is needed.
Objects land under `raw/bench=…/date=…/<session>/stream/<scenario>/`, the layout from the lake plan.

`rig.stream()` reads the tap in a **separate process**: against Synapse's simulator, a reader thread lost 0.2–0.8 %
of frames whenever the main process was busy (GIL starvation; ZMQ only buffers ~33 ms at 30 kHz). On a 2-core box with
the simulator on the same machine a few frames still go missing from plain CPU sharing; judge loss on the bench host.
`--source synthetic` streams generated frames at the configured rate in real time (no chip, no SciFi), so the upload
path can be tested now; `--sim` compresses the timeline for quick dry runs.

## Synapse API: checked against the real package

`nixel/rig.py` uses science-synapse 2.10.1: `Device` (configure/start/stop/info/query/stream_query), `Tap`
(ZeroMQ BroadbandFrame stream), and impedance/self-test/settings queries. It was tested end to end against Science's
own `synapse.simulator`: configure, start, tap discovery, 2 s capture at 30 kHz × 32 ch, stop. The simulator doesn't
implement impedance or self-test; the suite handles that cleanly.
Workaround included: `synapse.Config` keeps its node list at class level, so the suite resets it on every configure.

## Things to fill in or confirm

- `synapse.uri`, `meter.current_resolution_ma`, and the baseline settings.
- `layout.id_offset`: the SciFi's electrode numbering. Check it against a known electrode in the impedance map.
- What Synapse's `gain` means on this firmware (the probe shows read-backs).
- `registers.*`, if the settings schema exposes register access.

## Files

| File | Purpose |
|---|---|
| `run.py` | runner: one session per call, one run per test |
| `nixel_data/` | **data package**: schema, Science-HDF5 recordings, NWB export, session store, analyses, CLI |
| `DATA.md` | the data spec (formats, ids, units, versioning) |
| `tests/` | pytest suite for `nixel_data` |
| `config.yaml` | everything bench- and sweep-specific |
| `nixel/nyx1.py` | register map, encoders, chip-off / short / test-signal / pattern sequences |
| `nixel/layout.py` | electrode grid (4 panels × 6 × 22, R/T positions, nixel pairs) |
| `nixel/rig.py` | Synapse rig (real hardware) |
| `nixel/sim.py` | simulated rig (register-level chip model) |
| `nixel/regs.py` | register access: settings keys, your own hook, or none |
| `nixel/meter.py` | KWS-2303C manual entry, detection limit |
| `nixel/tests/*.py` | triage, probe, power, noise, throughput, impedance, offsets, spurs, crosstalk, freqresp, linearity, stream |
| `nixel_data/stream.py` | streaming backend: chunker, spool, sinks, uplink emulator, seal + verify |
