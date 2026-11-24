# Impedance

512 electrodes × 3 repeats in 0.0 min · medium **PBS** · reference **none** · notes: 

Measured through Synapse's impedance query (on-chip vimp drive). Drive level and frequency are set by the firmware and not reported, so compare runs only with the same firmware.

| panel | median_ohm | p5_ohm | p95_ohm | median_cv | flagged |
|---|---|---|---|---|---|
| 0 | 1.48e+05 | 1.02e+05 | 2.4e+05 | 0.0193 | 1 |
| 1 | 1.47e+05 | 1e+05 | 2.13e+05 | 0.0195 | 2 |
| 2 | 1.55e+05 | 9.4e+04 | 2.36e+05 | 0.022 | 0 |
| 3 | 1.54e+05 | 1.04e+05 | 2.74e+05 | 0.0209 | 2 |

Flags: open: 3, short: 2, unstable: 2

| electrode | panel | local | nixel | mag_median_ohm | phase_median_deg | mag_cv | flags |
|---|---|---|---|---|---|---|---|
| 75 | 0 | 75 | 37 | 6.31e+07 | -86.8 | 0.12 | open |
| 147 | 1 | 19 | 73 | 2.22e+03 | -8.24 | 0.0077 | short |
| 148 | 1 | 20 | 74 | 2.19e+03 | -9.27 | 0.00978 | short |
| 421 | 3 | 37 | 210 | 7.81e+07 | -86.7 | 0.425 | open, unstable |
| 442 | 3 | 58 | 221 | 6.19e+07 | -86.7 | 0.212 | open, unstable |

QC thresholds: open > 2e+07 Ω, short < 1e+04 Ω, |panel z| > 4.0, CV > 0.15.
