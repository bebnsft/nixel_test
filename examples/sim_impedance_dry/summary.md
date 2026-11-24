# Impedance

512 electrodes × 3 repeats in 0.0 min · medium **dry** · reference **none** · notes: 

Measured through Synapse's impedance query (on-chip vimp drive). Drive level and frequency are set by the firmware and not reported, so compare runs only with the same firmware.

| panel | median_ohm | p5_ohm | p95_ohm | median_cv | flagged |
|---|---|---|---|---|---|
| 0 | 6.06e+07 | 4.44e+07 | 8.81e+07 | 0.187 | 0 |
| 1 | 5.73e+07 | 3.93e+07 | 8.26e+07 | 0.202 | 2 |
| 2 | 6.29e+07 | 4.21e+07 | 9.33e+07 | 0.213 | 0 |
| 3 | 6.04e+07 | 4.68e+07 | 8.83e+07 | 0.198 | 0 |

Flags: short: 2

| electrode | panel | local | nixel | mag_median_ohm | phase_median_deg | mag_cv | flags |
|---|---|---|---|---|---|---|---|
| 147 | 1 | 19 | 73 | 2.22e+03 | -8.24 | 0.0077 | short |
| 148 | 1 | 20 | 74 | 2.19e+03 | -9.27 | 0.00978 | short |

Dry run: every electrode should read open (> 2e+07 Ω); flags are shorts (< 1e+04 Ω) and leaky sites. Repeatability is not flagged dry (very high |Z| is noisy by nature).
