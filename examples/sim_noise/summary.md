# Noise

Measured: **amplifier noise** (inputs shorted on-chip to substrate).

Datasheet: 4.5 µVrms at 200 V/V, 27 µVrms at 12.5 V/V.

| config | gain_rb | band | lfp µVrms (median) | spike µVrms (median) | full µVrms (median) | p95 full | gain source |
|---|---|---|---|---|---|---|---|
| G100_fs16000_b12_bp30-4365_n256 | 100 | 28.5–4365 Hz | 2.48 | 5.31 | 5.86 | 5.93 | internal_dac |
| G12.5_fs16000_b12_bp30-4365_n256 | 12.5 | 28.5–4365 Hz | 9.61 | 21 | 23.1 | 23.4 | internal_dac |
| G25_fs16000_b12_bp30-4365_n256 | 25 | 28.5–4365 Hz | 6.11 | 13.2 | 14.6 | 14.7 | internal_dac |
| G50_fs16000_b12_bp30-4365_n256 | 50 | 28.5–4365 Hz | 3.89 | 8.35 | 9.22 | 9.32 | internal_dac |
| G200_fs16000_b12_bp30-4365_n256 | 200 | 57.1–4365 Hz | 1.28 | 3.39 | 3.63 | 3.66 | internal_dac |
| G100_fs16000_b12_bp3.8-1450_n256 | 100 | 28.5–1445 Hz | 2.47 | 2.74 | 3.69 | 3.76 | internal_dac |
| G100_fs16000_b12_bp30-13489_n256 | 100 | 28.5–1.349e+04 Hz | 2.48 | 6.01 | 7.88 | 7.93 | internal_dac |
| G100_fs16000_b12_bp300-6000_n256 | 100 | 228–4365 Hz | 1.08 | 5.22 | 5.33 | 5.37 | internal_dac |

Flagged channels at baseline: 3

| channel | electrode | nixel | lfp | vrms_full_uv | flag |
|---|---|---|---|---|---|
| 81 | 162 | 81 | False | 29.4 | noisy |
| 141 | 282 | 141 | False | — | flat/dead |
| 145 | 290 | 145 | False | 29.1 | noisy |

Ping-pong offset removed per channel before spectra (see `pingpong_codes` in noise.csv).
