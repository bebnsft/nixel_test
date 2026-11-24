# Nixel test suite: NYX1-512 on SciFi 2, self-contained

Measures **power, noise, throughput and impedance** of the NYX1-512 using only the SciFi 2 (Synapse API) and an
inline USB-C power meter. No signal generator, no scope, no access to the chip's inputs.
Bench setup: **SETUP.md**.

```bash
pip install -r requirements.txt
python run.py all --sim --yes          # dry run on a simulated SciFi + NYX1 (~40 s)
python run.py probe                    # first thing on the real rig
python run.py noise throughput
python run.py power                    # prompts you for meter readings
python run.py impedance --medium PBS
```

Results: `results/<timestamp>_<test>/summary.md`, plus CSVs and plots.

## Each test has three tiers, depending on what the firmware exposes

`probe` decides the tier and writes `results/capabilities_latest.json`.

| Test | Synapse only | + same-electrode referencing accepted | + raw register access |
|---|---|---|---|
| **Power** | KWS readings, A-B-A sweeps of gain, cutoffs, mode and channel count; absolute vs "stopped" (chip reset state) | — | **chip-off floor** (host clock still running) and a **block-by-block ladder**: bandgap, DACs, ramp, nixels, ADC, serializers + bridge traffic |
| **Noise** | electrode + medium + amp (**as-is**, labelled); gain nominal or from DiskWriter `lsb_uv` | **amplifier-only** noise (both LNA inputs on one electrode) | **on-chip input short** (LNA inputs to substrate) + **measured gain** per channel from the internal test DAC (vDAC7 steps through the test bus) |
| **Throughput** | sequence gaps, duplicates, timestamp rate and jitter, stalls vs payload Mbps; SciFi self-test | — | **known-data tests**: fixed 0x2301 and incrementing patterns from the chip's serializers, every sample checked |
| **Impedance** | all 512 electrodes via Synapse's impedance query, per panel, repeats, retries, QC map (open/short/leaky/outlier/unstable) | — | — |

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
| `run.py` | runner, one results folder per test |
| `config.yaml` | everything bench- and sweep-specific |
| `nixel/nyx1.py` | register map, encoders, chip-off / short / test-signal / pattern sequences |
| `nixel/layout.py` | electrode grid (4 panels × 6 × 22, R/T positions, nixel pairs) |
| `nixel/rig.py` | Synapse rig (real hardware) |
| `nixel/sim.py` | simulated rig (register-level chip model) |
| `nixel/regs.py` | register access: settings keys, your own hook, or none |
| `nixel/meter.py` | KWS-2303C manual entry, detection limit |
| `nixel/tests/*.py` | probe, power, noise, throughput, impedance |
