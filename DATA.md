# Data spec: Nixel characterization (schema 1.1.0)

The rules every recording and result follows, so any data from the bench can be found, trusted and reanalysed later.
The code that enforces them is `nixel_data`; this file is the human-readable contract.

## 1. Layers

| Layer | What | Format | Written by |
|---|---|---|---|
| Raw | samples, sequence numbers, timestamps, electrode map | **Science Synapse HDF5** (same layout as `synapsectl read`, the DiskWriter node and Science's desktop app) | `Recording.write` |
| Results | metrics per channel / electrode / reading / config | **Parquet**, one table per metric, typed schema | `Run.add` → `Run.finish` |
| Provenance | who, when, device, firmware, capabilities, config, runs | **`manifest.json`** per session | `Session` |
| Human | summary + plots | `reports/<run_id>/` | bench tests |
| Exchange | standard neurophysiology format | **NWB 2.x**, on demand | `nixel_data.nwb.to_nwb` |

Science publishes the raw recording format but no bench-test protocol or results schema. Raw files therefore follow
Science exactly, and everything above raw is defined here.

## 2. Session folder

```
results/<YYYYMMDD-HHMMSS>_<device-serial>[_tag]/
  manifest.json
  SCHEMA.md                           data dictionary, generated from nixel_data/schema.py
  raw/<run_id>_<nnn>_<label>.h5       Science HDF5 (+ /general/nixel_test meta)
  tables/<table>/<run_id>.parquet     append-only: nothing is ever rewritten
  reports/<run_id>/                   summary.md, plots, log.txt, register_writes.csv
```

A **session** is one bench sitting (one `run.py` invocation). A **run** is one test within it (`noise-01`, `power-01`, ...).

## 3. Identity and joins

Every table row carries `session_id`, `run_id` and `test`. Rows that derive from a raw file also carry
`recording_id`, which is the file's stem and is listed in the `recordings` table. That gives three joins:
- row → `manifest.json` (device, firmware, capability tier, config)
- row → raw file
- raw file → its own metadata (`/general/nixel_test/meta_json` holds the same ids)

## 4. Raw HDF5 (Science layout + additions)

| Path | Type | Notes |
|---|---|---|
| `/acquisition/ElectricalSeries` | int32, flat | frame after frame; `width = len(electrodes/id)` |
| `/acquisition/timestamp_ns`, `unix_timestamp_ns`, `sequence_number` | uint64 | one per frame |
| root attrs | `sample_rate_hz`, `lsb_uv`, `session_start_time`, `session_description` | `lsb_uv` = 0 when unknown |
| `/general/device` | attr `device_type = "SciFi"` | |
| `/general/extracellular_ephys/electrodes/{id, channel_id, channel_type}` | uint32 | Science |
| `.../electrodes/reference_id` | int64 | **added**: reference electrode per channel (same as `id` = shorted input) |
| `/general/nixel_test` attr `meta_json` | JSON | **added**: test, config key, device read-back, input condition, medium, `lsb_source`, ids, hook events |

Science's readers ignore the additions, and `Recording.read` also opens files made by Science's own tools.

## 5. Results tables

Full column list: `SCHEMA.md` / `python -m nixel_data tables`. Conventions:
- **Units go in the column name**: `_uv`, `_ohm`, `_ma`, `_mw`, `_hz`, `_ppm`, `_ms`, `_us`, `_deg`. Plain numbers are counts or ratios.
- **`_req` vs `_rb`**: what was asked for vs what the device reported back. Analyse on `_rb`.
- **Provenance columns are mandatory** wherever they apply:
  - `input_condition`: `internal_short` | `same_electrode` | `as_is` | `test_dac` (| `test_dac+internal_short` for crosstalk)
  - `gain_source`: `internal_dac` | `device` | `lsb_uv (config)` | `nominal`
  - `medium`, `link`, `rail_basis`

  A number without them can't be interpreted.
- Missing values are NA, never 0 or empty strings.
- Validation rejects unknown columns (typos) and empty required ones before anything is written.

| Table | Grain |
|---|---|
| `recordings` | one raw file |
| `noise_channel` | channel × config |
| `gain_cal_channel` | channel × config (on-chip DAC gain) |
| `throughput_run` | config (stream or known pattern) |
| `impedance_measurement` | electrode × repeat |
| `impedance_electrode` | electrode (summary + QC flags) |
| `power_reading` | one meter reading |
| `power_delta` | sweep point (A-B-A delta + chip power) |
| `offset_channel` | channel × config (DC offset, ping-pong, headroom) |
| `offset_model_channel` | channel (constant mV at ADC + gain-scaling µV input-referred) |
| `spur` | tone × config × condition |
| `noise_psd` | log-frequency bin × config × condition |
| `correlation_summary` | config × band |
| `correlation_channel` | channel × config × band |
| `crosstalk_channel` | victim × direction |
| `freqresp_channel` | channel × config (HP/LP measured, by method) |
| `freqresp_curve` | frequency bin × config (\|H\| median, 5–95 %) |
| `linearity_point` | channel × DAC level |
| `linearity_channel` | channel × gain (gain, INL, compression) |
| `triage_step` | one link checked |
| `stream_run` | streaming scenario |
| `stream_chunk` | uploaded chunk |

Schema 1.1.0 only adds tables (minor bump): 1.0.0 sessions load and query alongside 1.1.0 ones.

## 6. Versioning

`SCHEMA_VERSION` is semver, and it's stored in every manifest.
- **patch**: docs only
- **minor**: new nullable column or new table (old readers still work)
- **major**: rename, removal or unit change. Write a migration in `nixel_data/schema.py` and never edit old Parquet files in place.

Analyses are pure functions in `nixel_data.analysis.*`, so any table can be recomputed from raw files when the method improves.
Record the package version (`manifest.package`) next to any number you publish.

## 7. Using the data

```python
from nixel_data import load, query, Recording
noise = load("results", "noise_channel")                       # pandas, every session
query("results", "SELECT gain_rb, median(vrms_full_uv) FROM noise_channel "
                 "WHERE input_condition='internal_short' GROUP BY 1")
rec = Recording.read("results/<session>/raw/noise-01_002_baseline.h5")
```
```bash
python -m nixel_data sessions
python -m nixel_data to-nwb results/<session>/raw/noise-01_002_baseline.h5 out.nwb
python -m nixel_data noise any_science_recording.h5          # works on synapsectl / DiskWriter files too
```
