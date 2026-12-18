"""Operational FNMOC Global025a bulk-wave correction for BEWARE-EWS (v2).

Supersedes the joint-linear v1 module. The coefficients come from the Wave
Glider calibration stored in ``config/fnmoc_correction_v2_config.json``.

What changed from v1, and why it matters here
---------------------------------------------
v1 applied a fitted multiplicative correction to BOTH Hs and Tp. Its Tp head
lowered overall RMSE by 5% while cutting the dispersion of the peak period to
0.588 of observed and pulling the 99th percentile 1.57 s short. Reef runup
scales with the deep-water wavelength, so installing that in an early-warning
system biases runup low on exactly the long-period swell it exists to warn
about. v2 therefore:

  Hs        constant offset, -0.538232 m (ties every fitted form on RMSE,
            keeps dispersion at 0.963 and has no slope to extrapolate)
  Tp        NOT corrected (the residual +0.31 s bias is accepted deliberately;
            the real error is spectral peak-selection in ~14% of hours, which
            no bulk correction repairs)
  Direction the v1 rotation head, unchanged, but with its predictors clamped
            to the calibration envelope so it saturates instead of
            extrapolating

The provenance guard is retained: the correction is valid only for FNMOC
Global025a Hs, true spectral peak period, and peak direction. PacIOOS, ERA5 and
the legacy FNMOC T01 field are rejected rather than silently corrected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np

DEFAULT_CONFIG = (
    Path(__file__).resolve().parent / "config" / "fnmoc_correction_v2_config.json"
)


def load_fnmoc_correction_config(config_path=None) -> dict:
    """Load and minimally validate the exported v2 calibration product."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"FNMOC v2 correction config not found: {path}")
    with path.open("r", encoding="utf-8") as stream:
        config = json.load(stream)
    if int(config.get("schema_version", 0)) != 2:
        raise ValueError(
            "This module requires the v2 correction config (schema_version 2). "
            "The v1 joint-linear config is superseded and must not be used."
        )
    required = ["fnmoc_Hs", "fnmoc_Tp", "fnmoc_dir_peak"]
    if config.get("required_fnmoc_fields") != required:
        raise ValueError("Unexpected correction predictors; expected " + ", ".join(required))
    forms = {k: config["corrections"][k]["form"] for k in ("Hs", "Tp", "Direction")}
    expected = {"Hs": "constant_offset", "Tp": "identity",
                "Direction": "joint_linear_rotation"}
    if forms != expected:
        raise ValueError(f"Unexpected v2 correction forms: {forms}")
    return config


def _validate_provenance(source_name: str, period_definition: str) -> None:
    source = str(source_name).lower()
    period = str(period_definition).lower()
    if "fnmoc" not in source or "global025a" not in source:
        raise ValueError(
            "The FNMOC correction is calibrated only for FNMOC Global025a. "
            f"Received source={source_name!r}."
        )
    if "peak" not in period or "mean" in period or "t01" in period:
        raise ValueError(
            "The FNMOC correction requires true spectral peak period "
            "(1/peak_wave_freq). The legacy mean_wav_per/T01 field is invalid. "
            f"Received period_definition={period_definition!r}."
        )


def _direction_rotation(hs: np.ndarray, tp: np.ndarray, direction: np.ndarray,
                        config: Mapping) -> np.ndarray:
    """Rotation angle in degrees, with predictors clamped to calibration support."""
    spec = config["corrections"]["Direction"]
    env = config["support_envelope"]
    if spec.get("clamp_features_to_support", True):
        hs = np.clip(hs, env["fnmoc_Hs"]["clamp_low"], env["fnmoc_Hs"]["clamp_high"])
        tp = np.clip(tp, env["fnmoc_Tp"]["clamp_low"], env["fnmoc_Tp"]["clamp_high"])
    theta = np.deg2rad(direction)
    features = np.column_stack([
        np.log(np.maximum(hs, 0.05)),
        np.log(np.maximum(tp, 1.0)),
        np.sin(theta),
        np.cos(theta),
    ])

    def head(name: str) -> np.ndarray:
        h = spec["heads"][name]
        z = (features - np.asarray(h["mean"], float)) / np.asarray(h["scale"], float)
        return float(h["intercept"]) + z @ np.asarray(h["coefficients"], float)

    return np.rad2deg(np.arctan2(head("sin_direction_delta"),
                                 head("cos_direction_delta")))


def apply_fnmoc_correction_v2(
    hs,
    tp,
    direction,
    *,
    source_name: str,
    period_definition: str,
    config_path=None,
) -> dict:
    """Apply the v2 correction and retain the unmodified input arrays."""
    _validate_provenance(source_name, period_definition)
    config = load_fnmoc_correction_config(config_path)

    raw_hs = np.asarray(hs, dtype=float)
    raw_tp = np.asarray(tp, dtype=float)
    raw_dir = np.asarray(direction, dtype=float)
    if raw_hs.shape != raw_tp.shape or raw_hs.shape != raw_dir.shape:
        raise ValueError("Hs, Tp, and direction must have identical shapes")

    corrected_hs = np.full(raw_hs.shape, np.nan)
    corrected_tp = np.full(raw_tp.shape, np.nan)
    corrected_dir = np.full(raw_dir.shape, np.nan)
    valid = (
        np.isfinite(raw_hs) & np.isfinite(raw_tp) & np.isfinite(raw_dir)
        & (raw_hs > 0.0) & (raw_tp > 0.0)
    )

    hs_spec = config["corrections"]["Hs"]
    tp_spec = config["corrections"]["Tp"]
    if np.any(valid):
        corrected_hs[valid] = np.clip(
            raw_hs[valid] - float(hs_spec["offset_m"]), *hs_spec["bounds"])
        # Tp is deliberately passed through unchanged; see the module docstring.
        corrected_tp[valid] = np.clip(raw_tp[valid], *tp_spec["bounds"])
        delta = _direction_rotation(raw_hs[valid], raw_tp[valid], raw_dir[valid], config)
        corrected_dir[valid] = (raw_dir[valid] + delta) % 360.0

    env = config["support_envelope"]
    outside = np.zeros(raw_hs.shape, dtype=bool)
    for values, name in [(raw_hs, "fnmoc_Hs"), (raw_tp, "fnmoc_Tp")]:
        outside |= valid & ((values < float(env[name]["min"]))
                            | (values > float(env[name]["max"])))

    return {
        "hs": corrected_hs,
        "tp": corrected_tp,
        "dir": corrected_dir,
        "hs_raw": raw_hs.copy(),
        "tp_raw": raw_tp.copy(),
        "dir_raw": raw_dir.copy(),
        "fnmoc_correction_outside_support": outside,
        "fnmoc_correction_valid": valid,
    }


def correct_fnmoc_forcing(
    forcing: Mapping[str, np.ndarray],
    *,
    source_name: str,
    period_definition: str,
    config_path=None,
) -> dict:
    """Correct a BEWARE-EWS forcing dict while preserving extra keys such as wind."""
    missing = [name for name in ("hs", "tp", "dir") if name not in forcing]
    if missing:
        raise KeyError(f"FNMOC forcing is missing required keys: {missing}")
    output = dict(forcing)
    output.update(apply_fnmoc_correction_v2(
        forcing["hs"], forcing["tp"], forcing["dir"],
        source_name=source_name,
        period_definition=period_definition,
        config_path=config_path,
    ))
    return output
