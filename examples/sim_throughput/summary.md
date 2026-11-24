# Throughput

End-to-end (chip → SciFi 2 → host). Loss limit 1e-06. Highest clean payload: **49.2 Mbps** (G100_fs16000_b12_bp30-4365_n256)

| config | payload_mbps | frames | missing | gap_events | loss_frac | fs_error_ppm | dt_jitter_us | max_stall_ms | width_mismatch | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| G100_fs2000_b16_bp30-4365_n64 | 2.05 | 6000 | 0 | 0 | 0 | -0.388 | 2.86 | 0.51 | 0 | True |
| G100_fs2000_b16_bp30-4365_n256 | 8.19 | 6000 | 0 | 0 | 0 | -1.61 | 2.78 | 0.512 | 0 | True |
| G100_fs8000_b14_bp30-4365_n64 | 7.17 | 24000 | 0 | 0 | 0 | 0.302 | 2.8 | 0.136 | 0 | True |
| G100_fs8000_b14_bp30-4365_n256 | 28.7 | 24000 | 0 | 0 | 0 | -0.678 | 2.82 | 0.137 | 0 | True |
| G100_fs16000_b12_bp30-4365_n64 | 12.3 | 48000 | 0 | 0 | 0 | 0.959 | 2.82 | 0.0746 | 0 | True |
| G100_fs16000_b12_bp30-4365_n256 | 49.2 | 48000 | 0 | 0 | 0 | -1.14 | 2.83 | 0.074 | 0 | True |
| G100_fs32000_b12_bp30-4365_n64 | 24.6 | 96000 | 0 | 0 | 0 | 1.61 | 2.83 | 0.0433 | 0 | True |
| G100_fs32000_b12_bp30-4365_n256 | 98.3 | 94781 | 1219 | 1203 | 0.0127 | -0.799 | 2.83 | 0.102 | 0 | False |
| G100_fs32000_b10_bp30-4365_n64 | 20.5 | 96000 | 0 | 0 | 0 | 0.199 | 2.82 | 0.0427 | 0 | True |
| G100_fs32000_b10_bp30-4365_n256 | 81.9 | 95272 | 728 | 728 | 0.00758 | 0.961 | 2.82 | 0.0704 | 0 | False |

## Known-pattern tests (chip serializers → host)

| test | config | pattern_samples | sample_errors | sample_error_rate | pattern_value_hex | matches_0x2301 | pattern_step | loss_frac |
|---|---|---|---|---|---|---|---|---|
| pattern_fixed | G100_fs16000_b12_bp30-4365_n256 | 12288000 | 0 | 0 | 0x2301 | True |  | 0 |
| pattern_incrementing | G100_fs16000_b12_bp30-4365_n256 | 12288000 | 2 | 1.63e-07 |  |  | 1 | 0 |

## SciFi self-test

all passed: True

| name | passed | report |
|---|---|---|
| spi_readback | True | sim |
| deserializer | True | sim |
