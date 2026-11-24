"""Versioned schema for every table the suite produces.

Each table is a long/tidy table: one row per (run, config, channel|electrode|point). Columns are typed and carry
units in their names (`_uv`, `_ohm`, `_ma`, `_hz`, `_ppm` ...), so a table read years later explains itself.
Bump SCHEMA_VERSION on any breaking change (renamed or removed column, changed unit); adding a nullable column is
not breaking. `validate()` enforces required columns and dtypes before anything is written.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

SCHEMA_VERSION = "1.1.0"     # 1.1.0: linearity, freqresp, correlation, crosstalk, offsets, spurs, PSD, streaming tables

# keys present on every row of every table
KEYS = {"session_id": "string", "run_id": "string", "test": "string"}


@dataclass(frozen=True)
class Table:
    name: str
    description: str
    columns: dict            # name -> pandas dtype
    required: tuple = ()
    docs: dict = field(default_factory=dict)


CONFIG_COLS = {"config_key": "string", "swept": "string", "gain_req": "float64", "gain_rb": "float64",
               "fs_hz": "float64", "bit_width": "Int64", "low_cutoff_rb_hz": "float64", "high_cutoff_rb_hz": "float64",
               "n_channels": "Int64"}

TABLES = {t.name: t for t in [
    Table("recordings", "One row per raw HDF5 recording saved by the suite.",
          {**KEYS, "recording_id": "string", "path": "string", **CONFIG_COLS, "n_frames": "Int64", "duration_s": "float64",
           "lsb_uv": "float64", "lsb_source": "string", "input_condition": "string", "medium": "string",
           "started_utc": "string", "seq_gaps": "Int64"},
          required=("recording_id", "path")),
    Table("noise_channel", "Input-referred noise per channel per configuration.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "channel": "Int64", "electrode_id": "Int64", "reference_id": "Int64",
           "nixel": "Int64", "is_lfp": "boolean", "input_condition": "string", "medium": "string", "gain_source": "string",
           "codes_per_uv": "float64", "vrms_lfp_uv": "float64", "vrms_spike_uv": "float64", "vrms_full_uv": "float64",
           "white_floor_nv_rthz": "float64", "pingpong_codes": "float64", "flat": "boolean", "flag": "string"},
          required=("channel", "vrms_full_uv")),
    Table("gain_cal_channel", "Gain measured with the on-chip test DAC, per channel.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "channel": "Int64", "electrode_id": "Int64",
           "codes_per_uv": "float64", "gain_vv_est": "float64", "step_codes": "Int64", "n_edges": "Int64",
           "hp_used_hz": "float64", "droop_corr": "float64"},
          required=("channel", "codes_per_uv")),
    Table("throughput_run", "Stream integrity per configuration (end-to-end chip -> host).",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "kind": "string", "link": "string", "payload_mbps": "float64",
           "frames": "Int64", "expected": "Int64", "missing": "Int64", "gap_events": "Int64", "dup_or_reorder": "Int64",
           "loss_frac": "float64", "width_mismatch": "Int64", "fs_from_ts_hz": "float64", "fs_error_ppm": "float64",
           "dt_median_ms": "float64", "dt_jitter_us": "float64", "max_stall_ms": "float64", "host_frames_per_s": "float64",
           "pattern_samples": "Int64", "pattern_value": "Int64", "pattern_step": "Int64", "sample_errors": "Int64",
           "sample_error_rate": "float64", "passed": "boolean", "message": "string"},
          required=("kind", "payload_mbps")),
    Table("impedance_measurement", "Every individual impedance reading.",
          {**KEYS, "repeat": "Int64", "electrode_id": "Int64", "panel": "Int64", "local": "Int64", "nixel": "Int64",
           "is_lfp": "boolean", "magnitude_ohm": "float64", "phase_deg": "float64", "ok": "boolean", "message": "string",
           "medium": "string", "reference": "string", "t_utc": "string"},
          required=("electrode_id", "magnitude_ohm")),
    Table("impedance_electrode", "Per-electrode summary across repeats, with QC flags.",
          {**KEYS, "electrode_id": "Int64", "panel": "Int64", "local": "Int64", "nixel": "Int64", "is_lfp": "boolean",
           "n_ok": "Int64", "mag_median_ohm": "float64", "mag_cv": "float64", "phase_median_deg": "float64",
           "panel_z": "float64", "flags": "string", "medium": "string"},
          required=("electrode_id", "mag_median_ohm")),
    Table("power_reading", "Every meter reading (probe-board VBUS).",
          {**KEYS, "label": "string", "kind": "string", "param": "string", "value": "string", "config_key": "string",
           "v": "float64", "i_ma": "float64", "i_std_ma": "float64", "n": "Int64", "p_meter_mw": "float64",
           "state_after": "string", "t_utc": "string"},
          required=("label", "i_ma")),
    Table("power_delta", "A-B-A current deltas vs baseline, converted to chip power.",
          {**KEYS, "param": "string", "value": "string", "config_key": "string", "delta_ma": "float64", "delta_err_ma": "float64",
           "resolved": "boolean", "detection_limit_ma": "float64", "chip_p_mw": "float64", "chip_p_lo_mw": "float64",
           "chip_p_hi_mw": "float64", "rail_basis": "string", "a_drift_ma": "float64", "payload_mbps": "float64"},
          required=("param", "delta_ma")),
    # ---- 1.1.0 ---------------------------------------------------------------------------------------------
    Table("linearity_point", "Step amplitude measured per channel at each test-DAC level (one row per channel x level).",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "channel": "Int64", "electrode_id": "Int64", "level": "Int64",
           "dac_step_codes": "Int64", "input_uv": "float64", "output_codes": "float64", "output_frac_fs": "float64",
           "clipped": "boolean"},
          required=("channel", "input_uv", "output_codes")),
    Table("linearity_channel", "Transfer-curve fit per channel: gain, integral nonlinearity, compression.",
          {**KEYS, **CONFIG_COLS, "channel": "Int64", "electrode_id": "Int64", "nixel": "Int64", "is_lfp": "boolean",
           "codes_per_uv": "float64", "gain_vv_est": "float64", "intercept_codes": "float64", "inl_pct_fs": "float64",
           "max_dev_codes": "float64", "compression_pct": "float64", "n_levels": "Int64", "max_level_frac_fs": "float64",
           "flag": "string"},
          required=("channel", "codes_per_uv")),
    Table("freqresp_channel", "Measured band edges per channel: HP from step decay, LP from step response and/or noise shape.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "channel": "Int64", "electrode_id": "Int64", "nixel": "Int64",
           "is_lfp": "boolean", "f_hp_step_hz": "float64", "tau_ms": "float64", "hp_fit_r2": "float64", "f_lp_step_hz": "float64",
           "f_lp_noise_hz": "float64", "lp_order_noise": "Int64", "method": "string", "flag": "string"},
          required=("channel", "method")),
    Table("freqresp_curve", "Magnitude response vs frequency, median and spread across channels.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "source": "string", "freq_hz": "float64", "mag_db_median": "float64",
           "mag_db_p5": "float64", "mag_db_p95": "float64"},
          required=("source", "freq_hz", "mag_db_median")),
    Table("correlation_summary", "Channel-to-channel correlation and common-mode share of the noise, per config and band.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "input_condition": "string", "band": "string", "n_used": "Int64",
           "mean_abs_r": "float64", "median_abs_r": "float64", "mean_abs_r_neighbor": "float64", "mean_abs_r_same_panel": "float64",
           "mean_abs_r_other_panel": "float64", "cm_var_frac": "float64", "pc1_var_frac": "float64", "cm_uvrms": "float64"},
          required=("band", "mean_abs_r")),
    Table("correlation_channel", "Per-channel correlation with the common mode and with its most-correlated partner.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "band": "string", "channel": "Int64", "electrode_id": "Int64",
           "nixel": "Int64", "is_lfp": "boolean", "r_to_cm": "float64", "max_abs_r": "float64", "partner_electrode_id": "Int64"},
          required=("channel", "r_to_cm")),
    Table("crosstalk_channel", "Coupling from test-DAC-driven aggressor nixels into victims (inputs shorted).",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "direction": "string", "channel": "Int64", "electrode_id": "Int64",
           "nixel": "Int64", "is_lfp": "boolean", "panel": "Int64", "coupling_db": "float64", "coupling_ratio": "float64",
           "floor_db": "float64", "resolved": "boolean"},
          required=("direction", "channel", "coupling_db")),
    Table("offset_channel", "DC output offset per channel per config (after the HP corner has settled).",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "channel": "Int64", "electrode_id": "Int64", "nixel": "Int64",
           "is_lfp": "boolean", "input_condition": "string", "mean_codes": "float64", "offset_pct_fs": "float64",
           "offset_mv_adc": "float64", "even_mean_codes": "float64", "odd_mean_codes": "float64", "pingpong_codes": "float64",
           "std_codes": "float64", "headroom_pct_fs": "float64", "flag": "string"},
          required=("channel", "mean_codes")),
    Table("offset_model_channel", "Offset split into a constant part (at the ADC) and a part that scales with gain (input-referred).",
          {**KEYS, "channel": "Int64", "electrode_id": "Int64", "nixel": "Int64", "is_lfp": "boolean", "const_mv_adc": "float64",
           "gain_scaling_uv_in": "float64", "gain_scaling_se_uv": "float64", "r2": "float64", "n_gains": "Int64"},
          required=("channel", "const_mv_adc")),
    Table("spur", "Narrow-band tones found in the noise spectrum, with how common and how coherent they are.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "input_condition": "string", "condition": "string", "rank": "Int64",
           "freq_hz": "float64", "family": "string", "prominence_db": "float64", "amp_uvrms": "float64", "amp_codes_rms": "float64",
           "prevalence_frac": "float64", "coherent_frac": "float64"},
          required=("freq_hz", "prominence_db")),
    Table("noise_psd", "Noise spectrum on log-spaced bins: median/5th/95th percentile across channels + common-mode share.",
          {**KEYS, "recording_id": "string", **CONFIG_COLS, "input_condition": "string", "condition": "string", "freq_hz": "float64",
           "asd_nv_rthz_median": "float64", "asd_nv_rthz_p5": "float64", "asd_nv_rthz_p95": "float64",
           "asd_codes_rthz_median": "float64", "coherent_frac": "float64"},
          required=("freq_hz", "asd_codes_rthz_median")),
    Table("triage_step", "One link in the chip -> SciFi -> host chain, checked in order; the first failure is the verdict.",
          {**KEYS, "step": "Int64", "name": "string", "ok": "boolean", "detail": "string", "value": "float64", "hint": "string"},
          required=("step", "name")),
    Table("stream_chunk", "One uploaded chunk in a streaming run: sizes, encode time, queueing and upload timing.",
          {**KEYS, **CONFIG_COLS, "scenario": "string", "sink": "string", "chunk": "Int64", "object_key": "string",
           "n_frames": "Int64", "seq_first": "Int64", "seq_last": "Int64", "t_first_frame_s": "float64", "t_closed_s": "float64",
           "t_upload_start_s": "float64", "t_acked_s": "float64", "lag_s": "float64", "bytes_raw": "Int64", "bytes_written": "Int64",
           "encode_ms": "float64", "upload_ms": "float64", "attempts": "Int64", "ok": "boolean", "sha256": "string",
           "verified": "boolean", "message": "string"},
          required=("scenario", "chunk")),
    Table("stream_run", "Streaming run summary: capture integrity while uploading, sustained rate, lag, spool, recovery.",
          {**KEYS, **CONFIG_COLS, "scenario": "string", "sink": "string", "link_mbps": "float64", "link_latency_ms": "float64",
           "fail_prob": "float64", "outage_s": "float64", "duration_s": "float64", "chunk_s": "float64", "workers": "Int64",
           "payload_mbps": "float64", "written_mbps": "float64", "compression_ratio": "float64", "upload_mbps": "float64",
           "frames": "Int64", "missing_frames": "Int64", "gap_events": "Int64", "loss_frac": "float64", "chunks": "Int64",
           "chunks_failed": "Int64", "chunks_verified": "Int64", "lag_p50_s": "float64", "lag_p95_s": "float64",
           "lag_max_s": "float64", "spool_max_mb": "float64", "drain_s": "float64", "encode_cpu_frac": "float64",
           "sealed": "boolean", "keeps_up": "boolean", "passed": "boolean", "message": "string"},
          required=("scenario", "payload_mbps")),
]}


def validate(table: str, rows) -> pd.DataFrame:
    """rows (list of dicts or DataFrame) -> DataFrame with exactly the schema's columns and dtypes.
    Unknown columns raise (typos are bugs); missing optional columns become NA."""
    t = TABLES[table]
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
    extra = set(df.columns) - set(t.columns)
    if extra:
        raise ValueError(f"{table}: columns not in schema {SCHEMA_VERSION}: {sorted(extra)}")
    for c in (*KEYS, *t.required):
        if c not in df.columns or df[c].isna().all():
            raise ValueError(f"{table}: required column '{c}' missing or empty")
    for c, dtype in t.columns.items():
        if c not in df.columns:
            df[c] = pd.Series([None] * len(df), index=df.index, dtype=dtype)
        else:
            df[c] = df[c].astype(dtype)
    return df[list(t.columns)]


def describe() -> str:
    """Markdown data dictionary (written into every session as SCHEMA.md)."""
    out = [f"# Data dictionary (schema {SCHEMA_VERSION})", ""]
    for t in TABLES.values():
        out += [f"## `{t.name}`", "", t.description, "", "| column | dtype | required |", "|---|---|---|"]
        out += [f"| {c} | {d} | {'yes' if c in KEYS or c in t.required else ''} |" for c, d in t.columns.items()]
        out.append("")
    return "\n".join(out)
