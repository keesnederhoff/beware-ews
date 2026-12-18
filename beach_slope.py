"""BEWARE-2 beach-slope corrections (McCall et al. 2024, equations 8--10).

The exact method requires baseline hydrodynamic components. The interpolated
method is an approximation between stored R2BsMod factors and the unit baseline.
Both methods reject extrapolation outside the calibrated slope range.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import xarray as xr
import warnings

REFERENCE_SLOPE = 0.10
CALIBRATED_RANGE = (0.05, 0.20)


def _slope(value):
    value = float(value)
    if not np.isfinite(value) or not CALIBRATED_RANGE[0] <= value <= CALIBRATED_RANGE[1]:
        raise ValueError('Beach slope must be finite and within 0.05--0.20; extrapolation is unsupported')
    return value


@dataclass(frozen=True)
class BeachSlopeComponents:
    """Reference-slope components in metres, aligned to the database axes.

    Arrays must have shape (nConditions, nProfiles), or the full R2data shape
    (nR2estimates, nConditions, nProfiles). Setup is relative to SWL; swash
    amplitudes use the paper's definition (4*sqrt(integrated variance)).
    """
    eta_surf: np.ndarray
    eta_swash: np.ndarray
    swash_ig: np.ndarray
    swash_inc: np.ndarray

    @classmethod
    def from_netcdf(cls, path, database):
        """Load components with explicit axis coordinates to prevent misalignment.

        Required variables: eta_surf, eta_swash, swash_ig, swash_inc. Required
        attribute: reference_beach_slope=0.10. Hs/Tp/WL and RRPId must match the
        baseline database, including order. Dimensions can be permuted in file.
        """
        with xr.open_dataset(Path(path)) as ds:
            if float(ds.attrs.get('reference_beach_slope', np.nan)) != REFERENCE_SLOPE:
                raise ValueError('Component file must declare reference_beach_slope=0.10')
            for name in ('Hs', 'Tp', 'WL', 'RRPId'):
                if name not in ds or not np.array_equal(ds[name].values, database[name].values):
                    raise ValueError(f'Component file {name} does not match database axis order')
            arrays = {}
            for name in cls.__dataclass_fields__:
                if name not in ds:
                    raise ValueError(f'Component file is missing {name}')
                var = ds[name]
                dims = ('nConditions', 'nProfiles')
                if 'nR2estimates' in var.dims:
                    dims = ('nR2estimates',) + dims
                if set(var.dims) != set(dims):
                    raise ValueError(f'{name} has unsupported dimensions {var.dims}')
                arrays[name] = np.asarray(var.transpose(*dims).values, dtype=float)
            return cls(**arrays)


def exact_slope_factor(slope, components, r2_shape):
    """Evaluate published equations 9--10; alpha_b is not the total R2 factor."""
    slope = _slope(slope)
    if not isinstance(components, BeachSlopeComponents):
        raise ValueError('Exact slope correction requires BeachSlopeComponents; no automatic interpolation fallback')
    values = []
    for name in components.__dataclass_fields__:
        value = np.asarray(getattr(components, name), dtype=float)
        if value.shape not in (tuple(r2_shape), tuple(r2_shape[1:])):
            raise ValueError(f'{name} must match R2data or its condition/profile axes')
        if not np.isfinite(value).all():
            raise ValueError(f'{name} contains non-finite values')
        if name.startswith('swash') and np.any(value < 0):
            raise ValueError(f'{name} must be nonnegative')
        values.append(np.broadcast_to(value, r2_shape))
    surf, swash, ig, inc = values
    alpha = (slope / REFERENCE_SLOPE) ** (1 / np.e)
    denominator = surf + swash + 0.5 * np.hypot(ig, inc)
    numerator = surf + alpha * swash + 0.5 * np.hypot(ig, alpha * inc)
    if np.any(denominator <= 0):
        raise ValueError('Reference runup component sum must be positive')
    factor = numerator / denominator
    if not np.isfinite(factor).all() or np.any(factor < 0):
        raise ValueError('Components produce invalid slope correction factors')
    return factor


def interpolated_slope_factor(slope, database, r2_shape):
    """Piecewise linear interpolation of stored factors, including F(0.10)=1."""
    slope = _slope(slope)
    shape = tuple(r2_shape[1:])
    if slope == REFERENCE_SLOPE:
        return np.ones(shape)
    if 'BsMod' not in database or 'R2BsMod' not in database:
        raise ValueError('Interpolated correction requires BsMod and R2BsMod')
    knots = np.asarray(database.BsMod.values, dtype=float)
    factors = np.asarray(database.R2BsMod.transpose('nBsvariation', 'nConditions', 'nProfiles').values, dtype=float)
    if knots.ndim != 1 or factors.shape != (len(knots),) + shape:
        raise ValueError('Stored slope factors have incompatible dimensions')
    if not np.isfinite(knots).all() or len(np.unique(knots)) != len(knots):
        raise ValueError('Stored slopes must be finite and unique')
    if not np.isfinite(factors).all():
        raise ValueError('Stored slope factors must be finite')
    ref = np.flatnonzero(np.isclose(knots, REFERENCE_SLOPE, rtol=0, atol=1e-7))
    if len(ref):
        if not np.allclose(factors[ref[0]], 1, rtol=0, atol=1e-7):
            raise ValueError('Stored reference-slope factor must equal one')
    else:
        knots = np.append(knots, REFERENCE_SLOPE)
        factors = np.concatenate([factors, np.ones((1,) + shape)])
    order = np.argsort(knots); knots = knots[order]; factors = factors[order]
    exact = np.flatnonzero(np.isclose(knots, slope, rtol=0, atol=1e-7))
    if len(exact):
        result = factors[exact[0]].copy()
    else:
        if not knots[0] <= slope <= knots[-1]:
            raise ValueError('Requested slope is outside available correction knots')
        right = np.searchsorted(knots, slope); left = right - 1
        weight = (slope - knots[left]) / (knots[right] - knots[left])
        result = (1 - weight) * factors[left] + weight * factors[right]
    invalid = result < 0
    if invalid.any():
        warnings.warn(f'{invalid.sum()} negative slope factors excluded as NaN; inspect stored R2BsMod', RuntimeWarning)
        result[invalid] = np.nan
    return result
