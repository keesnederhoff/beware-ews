# Beach slope correction

McCall et al. (2024), equations 8–10:
https://nhess.copernicus.org/articles/24/3597/2024/

Both methods support slopes 0.05–0.20. Neither extrapolates or silently switches
methods. The default slope remains 0.10, leaving baseline results unchanged.
Corrections are applied to individual database estimates before condition lookup
and probability aggregation, including GMIND. They affect all database query APIs.

## Approximate interpolation of stored factors

```python
from beware_ews import BEWARE2Database
db = BEWARE2Database('BEWARE2data.nc', beach_slope=0.07,
                     slope_method='interpolated')
print(db.slope_correction_metadata)
```

This uses piecewise linear interpolation in slope of `R2BsMod` for each database
condition/profile, including factor 1 at slope 0.10. Stored endpoints are retained
exactly when physically valid. Negative factors in the source database are
excluded as NaN with a warning and a count in `slope_correction_metadata`, rather
than producing negative runup. This is an approximation, not evaluation of the
published formula. The local production file contains five such negative factors
across its two stored slope alternatives.

## Exact evaluation of the published formula

```python
from beware_ews import BEWARE2Database, BeachSlopeComponents
components = BeachSlopeComponents(
    eta_surf=surf_zone_setup, eta_swash=swash_zone_setup,
    swash_ig=infragravity_swash, swash_inc=incident_swash)
db = BEWARE2Database('BEWARE2data.nc', beach_slope=0.07,
                     slope_method='exact', slope_components=components)
```

All four components must come from baseline slope 0.10 simulations, be in metres,
and follow the database condition and profile ordering. Setup is relative to SWL;
do not supply total water-level elevation. Swash amplitudes are 4*sqrt(integrated
variance), not significant offshore wave heights or standard deviations. Arrays
must have `(nConditions, nProfiles)` shape or the complete
`(nR2estimates, nConditions, nProfiles)` shape. Two-dimensional inputs give one
factor shared across estimates. Three-dimensional inputs preserve estimate-specific
component information. Supplying arrays makes the caller responsible for ordering.

Alternatively, `slope_components='baseline_components.nc'` loads a component file
containing the four named variables. It must include `Hs`, `Tp`, `WL`, and `RRPId`
identical to the database and `reference_beach_slope=0.10` as a global attribute.
Named dimensions are transposed automatically to database order.

The formula uses alpha=(slope/0.10)^(1/e), then

```
F = (eta_surf + alpha*eta_swash + 0.5*hypot(swash_ig, alpha*swash_inc))
    / (eta_surf + eta_swash + 0.5*hypot(swash_ig, swash_inc))
```

Runup estimates are multiplied by F, not directly by alpha. "Exact" means exact
evaluation of this parameterization, not a new process-model simulation. The
distributed BEWARE2 database does not contain these hydrodynamic components;
they must be obtained from the underlying simulations. Missing components raise
an error; stored factors are not used as a substitute.

`db.set_beach_slope(0.07, method=..., components=...)` changes an existing database
and rebuilds query caches. Each call resets from its original NetCDF R2data, so
corrections never accumulate. Any separately applied friction modification must
be reapplied afterwards. Do not also apply a slope modifier in an external script.

The paper validated friction and slope changes separately; combining them is an
additional approximation. Changing slope alone does not fix differences in
spatial friction, wave direction, or 2D geometry between BEWARE and XBeach runs.

Verification: `python -m unittest discover -s tests -p test_beach_slope.py`

For the Roi-Namur corrected historical forcing, run:

```powershell
python historical_actual_slopes.py
```

This uses the measured slopes of the 100 XBeach transects and compares them with
0.10 using interpolation. It processes P5, P3 and Event2014 for reef cf=0.01/0.05.
Default output is the `interpolated_actual_slopes` folder inside the existing
100-gauge comparison folder on M:. All 100 gauges remain in hourly CSVs; actual
results are NaN for missing, questionable or unsupported slopes (no clipping).
Use `--event P5 --cf 0.05` to select one comparison. `examples_actual_slopes.py`
is an equivalent entry point. These scripts reuse archived inputs, with no
forcing downloads or new XBeach simulations. Output includes R2%, z2% with the
actual archived tide added once, summary CSV, figure and source-hash manifest.
