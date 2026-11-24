# Bench setup: Nixel on SciFi 2, no external connections

The only extra hardware is the **KWS-2303C** USB-C meter. Every stimulus and every short comes from the
chip itself, through Synapse.

```
 SciFi 2 USB-C port ──► [KWS-2303C  IN → OUT] ──► USB-C cable ──► Nixel probe board (LDOs + USB bridge + NYX1)
        │                                                              │
     laptop  (WiFi, or USB data on port 3)                       electrode array (dry, or in PBS for impedance)
```

## 1. The meter

1. The meter's **IN** goes to the SciFi side and **OUT** to the Nixel side. Its screen only wakes when both ends are connected.
2. **Check the link before trusting any reading.** Run `python run.py probe` once *without* the meter and once
   *with* it, then compare `stream` in the two `capabilities.json` files (frames, `seq_gaps`, `fs_from_timestamps`).
   If the meter knocks the link from USB 3 down to USB 2 (or breaks it), stop. Board power in that state is not normal operation.
3. Set `meter.current_resolution_ma` to what the screen actually shows (0.0001 A → 0.1). That sets the
   detection limit in the power report.
4. While a power point is being read, look at the meter's **curve page**. Only enter readings once the trace is flat.

## 2. The SciFi 2

- **Unplug the charger** for noise runs: charging switchers couple into the recordings. For power runs it
  doesn't matter, because the meter sits on the probe side.
- Note whether you control it over **WiFi or USB** (port 3 is the only data port). Throughput results are end to end,
  so run the lossy points over both links to tell radio losses from on-device ones.
- Leave it running on the bench for 10 minutes before measuring, so the probe board reaches a stable temperature.

## 3. The array, per test

| Test | Array condition | Why |
|---|---|---|
| probe | anything | only checks settings and streaming |
| power | anything, but **the same for the whole session** | the medium barely changes chip current; consistency matters more |
| noise | anything with `internal_short` / `same_electrode`; **dry and covered** if it ends up `as_is` | the on-chip short ignores the electrodes; as-is noise is dominated by the medium |
| throughput | anything | integrity only |
| impedance (open check) | **dry**, clean, nothing touching the sites | every site should read open; low readings are shorts or leaks |
| impedance (real values) | **PBS** (or saline) covering the whole array, reference in the bath, wait 30 min | realistic \|Z\|; rerun after soaking to see the trend |

Write the medium on the command line (`--medium PBS`) so it lands in every report.
Optional: a metal box or foil tent over the probe (it doesn't need a wire) cuts room pickup in `as_is` noise runs.

## 4. Order to run things

1. `python run.py probe`. Read `summary.md`: the capability table tells you which tier each test will run at.
2. **Register access:** if the settings schema shows keys that look like register or SPI access, put them in
   `registers.settings` (or write a `hook`), set `registers.mode`, and rerun probe until
   `scratch register round-trip` is **True**. If nothing is exposed, ask Science support for raw SPI or register
   access to the NYX1. It unlocks the best version of three of the four tests.
3. `python run.py throughput`: quick and harmless.
4. `python run.py noise`
5. `python run.py power`: manual meter entry. The run prints its length up front (~30 min with the default sweep).
6. `python run.py impedance --medium dry`, then the PBS run.

## 5. What the suite writes to the chip, and how it undoes it

- Without register access: nothing beyond normal Synapse configurations.
- With register access, every write is logged to `register_writes.csv`. These are:
  - scratch-register round-trip (0x60–0x65, reserved by the datasheet for SPI testing);
  - the chip-off sequence and the block ladder (power test);
  - LNA input switches to `sub` (noise);
  - vDAC7/vDAC8 and the test bus (gain cal);
  - test-pattern start sequences (throughput).
- After each of these, the test reconfigures and restarts through Synapse, and the run always ends with the device stopped.
  The firmware rewrites the chip on the next configure, so nothing hand-written is left behind.
