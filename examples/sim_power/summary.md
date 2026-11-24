# Power

Meter: simulated KWS-2303C, 3 readings/point. Baseline `G100_fs16000_b12_bp30-4365_n256`.

Link check with meter inline: {'frames': 47999, 'seq_gaps': 1, 'expected': 48000}

**Detection limit:** 0.48 mA (display resolution 1.0 mA, A-to-A scatter 0.18 mA). Deltas below it are greyed out, not fitted.

## Absolute chip current

| quantity | i_ma | chip_p_mw_range | chip_p_mw_point |
|---|---|---|---|
| chip core, serializers off (ladder 'adc' – chip off) | 13 | 15.6–32.5 | 25.2 |
| serializers + USB-bridge traffic (baseline – ladder 'adc') | 18.1 | 21.7–45.2 | 35.1 |
| total: baseline – chip off (regs, clock running) (includes bridge traffic) | 31.1 | 37.3–77.7 | 60.3 |
| reset-state chip current (what 'stopped' still burns) | 1 | 1.2–2.5 | 1.94 |

Chip power from VBUS current is a range (rails are 1.2 V and 2.5 V); the point estimate uses the datasheet's analog/digital split. Datasheet: ≤ 30 mW at 32 kHz / 12-bit / 160 MHz clock; ~15 mW at 16 kHz / 10-bit / 20 MHz.

## Reference states

| label | i_ma | i_std_ma | p_meter_mw | state_after |
|---|---|---|---|---|
| stopped (chip reset defaults) | 39 | 0 | 197 | kStopped |
| streaming baseline | 69 | 0 | 348 | kRunning |
| chip off (regs, clock running) | 38 | 0 | 192 | kRunning |

## Block-by-block ladder (from chip-off)

| label | i_ma | block_delta_ma |
|---|---|---|
| ladder + bandgap+iref | 39 | 1 |
| ladder + dacs | 40.3 | 1.33 |
| ladder + ramp | 41 | 0.667 |
| ladder + nixels | 50 | 9 |
| ladder + adc | 51 | 1 |
| ladder + serializers | 69 | 18 |

The serializer step also restarts data flow, so it contains the USB bridge's traffic current. Chip-only serializer power and bridge traffic can't be split from VBUS alone; use the bridge datasheet's current-vs-throughput figure for an estimate.

## Sweep deltas vs baseline

Gain/cutoffs: chip power = 2.5 V × ΔI (analog rails). Mode/channels: range 1.2–2.5 V × ΔI, point at 1.94 V.

| label | delta_ma | delta_err_ma | resolved | chip_p_mw | chip_p_lo_mw | chip_p_hi_mw | a_drift_ma | rb_gain | rb_sample_rate_hz | rb_bit_width | rb_low_cutoff_hz |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gain=12.5 | -0.333 | 0.167 | False | -0.833 | -0.833 | -0.833 | 0.667 | 12.5 | 16000 | 12 | 28.5 |
| gain=25.0 | -0.667 | 0.236 | True | -1.67 | -1.67 | -1.67 | 0 | 25 | 16000 | 12 | 28.5 |
| gain=50.0 | -0.333 | 0.167 | False | -0.833 | -0.833 | -0.833 | -0.667 | 50 | 16000 | 12 | 28.5 |
| gain=200.0 | 0.333 | 0.333 | False | 0.833 | 0.833 | 0.833 | 0 | 200 | 16000 | 12 | 57.1 |
| high_cutoff_hz=1450 | 4 | 0 | True | 10 | 10 | 10 | 0 | 100 | 16000 | 12 | 28.5 |
| high_cutoff_hz=13489 | -1 | 0 | True | -2.5 | -2.5 | -2.5 | 0 | 100 | 16000 | 12 | 28.5 |
| low_cutoff_hz=3.8 | 0 | 0 | False | 0 | 0 | 0 | 0 | 100 | 16000 | 12 | 28.5 |
| low_cutoff_hz=300 | 0 | 0 | False | 0 | 0 | 0 | 0 | 100 | 16000 | 12 | 228 |
| mode=32000,10 | 12 | 0 | True | 23.3 | 14.4 | 30 | 0 | 100 | 32000 | 10 | 28.5 |
| mode=32000,12 | 19.3 | 0.333 | True | 37.5 | 23.2 | 48.3 | 0 | 100 | 32000 | 12 | 28.5 |
| mode=8000,14 | -7 | 0 | True | -13.6 | -17.5 | -8.4 | 0 | 100 | 8000 | 14 | 28.5 |
| mode=2000,16 | -15 | 0 | True | -29.1 | -37.5 | -18 | 0 | 100 | 2000 | 16 | 28.5 |
| n_channels=64 | -20 | 0 | True | -38.8 | -50 | -24 | 0 | 100 | 16000 | 12 | 28.5 |
| n_channels=128 | -13.7 | 0.333 | True | -26.5 | -34.2 | -16.4 | 0 | 100 | 16000 | 12 | 28.5 |

## Fitted models

| model | slope | slope_se | unit | r2 | n_points |
|---|---|---|---|---|---|
| ΔI vs channels | 0.105 | 0.00193 | mA per channel | 1 | 3 |
| ΔI vs payload Mbps | 0.375 | 0.00755 | mA per Mbps | 0.999 | 5 |

Channel-count slope includes the extra USB-bridge traffic for each channel; the mode slope is chip ADC/serializer + bridge per Mbps. Separate them with register access (chip-off ladder).

