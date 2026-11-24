# Probe report

Device: {'name': 'SimSciFi2', 'serial': 'SIM0001', 'firmware_version': 1, 'synapse_version': 2} · NYX1 peripheral id **100**

## What the suite can do on this rig

| capability | available | unlocks |
|---|---|---|
| raw register write | True | chip-off power baseline, internal input short, internal test signal |
| raw register read | True | verified writes, block-by-block power ladder |
| raw SPI words (soft cmd) | True | fixed/incrementing test patterns for throughput |
| scratch register round-trip | True | proves the register path is the real chip |
| same-electrode reference | True | amplifier-only noise without register access |
| streaming tap | True | noise, throughput |

## Acceptance of Synapse settings

| kind | requested | accepted | message | rb_gain | rb_sample_rate_hz | rb_bit_width | rb_low_cutoff_hz | rb_high_cutoff_hz | rb_n_channels | rb_peripheral_id |
|---|---|---|---|---|---|---|---|---|---|---|
| mode | 32000Hz/10b | True |  | 100 | 32000 | 10 | 28.5 | 4365 | 256 | 100 |
| mode | 16000Hz/12b | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| mode | 32000Hz/12b | True |  | 100 | 32000 | 12 | 28.5 | 4365 | 256 | 100 |
| mode | 8000Hz/14b | True |  | 100 | 8000 | 14 | 28.5 | 4365 | 256 | 100 |
| mode | 2000Hz/16b | True |  | 100 | 2000 | 16 | 28.5 | 4365 | 256 | 100 |
| mode | 30000Hz/12b | True |  | 100 | 30000 | 12 | 28.5 | 4365 | 256 | 100 |
| mode | 20000Hz/12b | True |  | 100 | 20000 | 12 | 28.5 | 4365 | 256 | 100 |
| gain | 12.5 | True |  | 12.5 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| gain | 25 | True |  | 25 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| gain | 50 | True |  | 50 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| gain | 100 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| gain | 200 | True |  | 200 | 16000 | 12 | 57.1 | 4365 | 256 | 100 |
| gain | 1 | True |  | 12.5 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| gain | 20 | True |  | 20 | 16000 | 12 | 22.8 | 4365 | 256 | 100 |
| cutoff | 3.8-1450 | True |  | 100 | 16000 | 12 | 28.5 | 1445 | 256 | 100 |
| cutoff | 30-4365 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| cutoff | 300-6000 | True |  | 100 | 16000 | 12 | 228 | 4365 | 256 | 100 |
| cutoff | 457-13489 | True |  | 100 | 16000 | 12 | 228 | 13489 | 256 | 100 |
| cutoff | 0.5-7500 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| channel_scheme | pairs | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 8 | 100 |
| channel_scheme | single_ended | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 8 | 100 |
| channel_scheme | same_electrode | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 8 | 100 |
| n_channels | 64 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 64 | 100 |
| n_channels | 128 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 128 | 100 |
| n_channels | 256 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |
| n_channels | 512 | True |  | 100 | 16000 | 12 | 28.5 | 4365 | 256 | 100 |

## Settings schema (look here for register / clock / test-mode keys)

| name | kind | description | value |
|---|---|---|---|
| led_brightness | kInt |  | 3 |
| nyx1_reg_write | kInt | (addr<<16)|value | 0 |
| nyx1_reg_read_addr | kInt |  | 0 |
| nyx1_reg_read_value | kInt |  | 0 |

## Self-test

| name | passed | report |
|---|---|---|
| spi_readback | True | sim |
| deserializer | True | sim |

## Baseline stream

```
{'frames': 48000, 'frame_width': 256, 'fs_reported': 16000, 'fs_from_timestamps': 16000.00182403821, 'seq_gaps': 0, 'code_min': -699.0, 'code_max': 669.0, 'channels_flat': 1}
```
