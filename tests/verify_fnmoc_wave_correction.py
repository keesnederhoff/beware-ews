"""Verification for the v2 FNMOC correction inside BEWARE-EWS.

Run:  <beware_ews python> tests/verify_fnmoc_wave_correction.py
Exits non-zero on any failure.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fnmoc_wave_correction import (  # noqa: E402
    apply_fnmoc_correction_v2, correct_fnmoc_forcing, load_fnmoc_correction_config,
)

OK = "FNMOC Global025a"
PERIOD = "peak wave period (1/peak_wave_freq)"

# Works both in the package folder and in the installed tests/ subfolder.
NAME = "fnmoc_correction_v2_config.json"
HERE = Path(__file__).resolve().parent
for base in (HERE, HERE.parent, HERE.parent.parent):
    if (base / "config" / NAME).exists():
        CONFIG = base / "config" / NAME
        break
else:
    raise FileNotFoundError(f"could not locate config/{NAME} near {HERE}")

failures = []


def check(name, condition):
    if condition:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}")
        failures.append(name)


config = load_fnmoc_correction_config(CONFIG)
offset = float(config["corrections"]["Hs"]["offset_m"])

hs = np.array([2.0, 2.5, 3.0, 3.5, 5.0, 7.0])
tp = np.array([10.0, 12.0, 14.0, 15.0, 16.0, 18.0])
dp = np.array([10.0, 20.0, 45.0, 350.0, 30.0, 25.0])
out = apply_fnmoc_correction_v2(hs, tp, dp, source_name=OK, period_definition=PERIOD,
                                config_path=CONFIG)

print("v2 FNMOC correction checks")
check("Hs is the raw value minus the constant offset",
      np.allclose(out["hs"], np.clip(hs - offset, 0, 10)))
check("Tp is passed through unchanged", np.allclose(out["tp"], tp))
check("direction stays wrapped to [0, 360)",
      bool(np.all((out["dir"] >= 0) & (out["dir"] < 360))))
check("raw arrays are retained", np.allclose(out["hs_raw"], hs))
check("storm rows are flagged outside the calibration envelope",
      bool(out["fnmoc_correction_outside_support"][-1]))
check("in-range rows are not flagged",
      not bool(out["fnmoc_correction_outside_support"][0]))

# the guard must saturate, not extrapolate: a 7 m sea state gets a modest rotation
rot = (out["dir"][-1] - dp[-1] + 180) % 360 - 180
check("direction head saturates outside support (|rotation| < 20 deg)", abs(rot) < 20.0)

# provenance guards
for bad_source, bad_period, label in [
    ("PacIOOS WaveWatch III", PERIOD, "PacIOOS source rejected"),
    ("ERA5 reanalysis", PERIOD, "ERA5 source rejected"),
    (OK, "mean wave period T01", "T01 period rejected"),
]:
    try:
        apply_fnmoc_correction_v2(hs, tp, dp, source_name=bad_source,
                                  period_definition=bad_period, config_path=CONFIG)
        check(label, False)
    except ValueError:
        check(label, True)

# the superseded v1 config must be refused outright wherever it still exists
v1_config = None
for base in list(HERE.parents)[:5]:
    for candidate in (base / "fnmoc_joint_correction_config.json",
                      base / "config" / "fnmoc_joint_correction_config.json"):
        if candidate.exists():
            v1_config = candidate
            break
    if v1_config:
        break
if v1_config is not None:
    try:
        load_fnmoc_correction_config(v1_config)
        check("superseded v1 config is refused", False)
    except ValueError:
        check("superseded v1 config is refused", True)
else:
    print("  SKIP  superseded v1 config not present to test against")

# forcing dict round trip keeps extra keys
forcing = {"hs": hs, "tp": tp, "dir": dp, "wind": np.full(hs.shape, 7.0)}
result = correct_fnmoc_forcing(forcing, source_name=OK, period_definition=PERIOD,
                               config_path=CONFIG)
check("extra forcing keys survive", np.allclose(result["wind"], 7.0))
check("NaN and non-positive inputs stay NaN",
      bool(np.isnan(apply_fnmoc_correction_v2(
          np.array([np.nan, 0.0]), np.array([12.0, 12.0]), np.array([20.0, 20.0]),
          source_name=OK, period_definition=PERIOD, config_path=CONFIG)["hs"]).all()))

if failures:
    print(f"\n{len(failures)} check(s) FAILED: {failures}")
    sys.exit(1)
print("\nAll v2 FNMOC correction checks passed.")
