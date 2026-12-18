# FNMOC correction in BEWARE-EWS (v2)

Calibrated against Wave Glider Deployment 1 off Roi-Namur, 2310 Offshore-North
deep-water hours, 2025-12-09 to 2026-04-05. Blocked cross-validation with a 24 h
embargo.

## What it does

| parameter | form | equation |
|---|---|---|
| Hs | constant offset | `Hs_corr = clip(Hs - 0.538232, 0, 10)` |
| Tp | **none** | `Tp_corr = Tp` |
| direction | rotation, clamped to support | `Dp_corr = (Dp + atan2(v, u)) mod 360` |

Blocked out-of-sample skill: Hs RMSE 0.577 -> 0.212 m and bias +0.538 -> -0.001 m;
direction RMSE 27.5 -> 18.6 deg with hours above 30 deg error halved from 20% to
10%; Tp unchanged at 2.116 s with a +0.31 s bias.

## Why Tp is left alone

The v1 module corrected Tp and it must not be reinstated. Its Tp head lowered
overall RMSE 5% by cutting the dispersion of the peak period to 0.588 of observed,
pulling the 99th percentile 1.57 s short and raising top-decile error from 1.54 s
to 2.32 s. Runup scales with the deep-water wavelength, so that biases warnings low
on the long-period swell the system exists to catch.

The underlying error is not a bias at all: FNMOC's peak period is excellent most of
the time (median error -0.04 s) and wrong by more than 3 s in 13.9% of hours, where
it reports the peak of the wrong spectral partition. A selector over FNMOC's own
partition periods was built and tested (`fit_tp_partition_selector.py`): an oracle
reaches 0.99 s, but a classifier on FNMOC bulk state achieves pick accuracy 0.434
against 0.433 for always taking the reported peak. The information is in the file
and is not predictable from bulk parameters. A real fix needs the 2D spectra.

## Guards

- **Provenance.** Only FNMOC Global025a with a true spectral peak period is accepted.
  PacIOOS, ERA5 and the legacy T01 field raise `ValueError` rather than being
  silently corrected. The realtime Kwajalein example still defaults to PacIOOS, so
  it is unaffected until that is changed deliberately.
- **Schema.** The module refuses any config that is not `schema_version: 2`, so the
  superseded v1 file cannot be loaded even if it is still on disk. The installer
  deletes it from the repo.
- **Extrapolation.** Nothing is calibrated above `fnmoc_Hs` 3.50 m, and Roi's
  flooding events are above it. Direction-head predictors are clamped to the 1st-99th
  percentile envelope so the rotation saturates; the Hs offset is a constant and
  degrades gracefully. Rows outside the envelope are flagged in
  `fnmoc_correction_outside_support` and counted in the run log.

## Usage

    from wave_lut import extract_wave_timeseries_lut   # or the calling site in use

    extract_wave_timeseries_lut(
        ...,
        fnmoc_correction_config='config/fnmoc_correction_v2_config.json',
        wave_source='FNMOC Global025a',
        period_definition='peak wave period (1/peak_wave_freq)',
    )

Omit `fnmoc_correction_config` and behaviour is unchanged from the stock repo.

## Install

    powershell -ExecutionPolicy Bypass -File install_into_beware_ews.ps1

It verifies `wave_lut.py` is the exact file this package was built against, backs it
up to `wave_lut.py.bak-before-fnmoc-v2`, installs the module, config, doc and test,
removes the superseded v1 config, byte-compiles everything and runs the test suite.

Source of truth for the calibration:
`M:\ews_roi_namur\02_data_analysis\waves_kwajalein_2025\ensemble_idea\v2_recalibration\`
