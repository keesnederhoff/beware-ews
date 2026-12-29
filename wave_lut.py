"""
LUT-based wave downscaling module for beware-ews.

Provides pre-computed lookup table (LUT) interpolation as an alternative to
dynamic SnapWave downscaling. The LUT contains spatial wave maps for discrete
offshore wave conditions (Hs, Tp, Dir). For a given time series of offshore
forcing (from WW3 or ERA5), the module interpolates between LUT scenarios to
produce nearshore wave maps, then extracts time series at transect locations.

Three interpolation methods are available:
  - 'linear': Grid-based multilinear interpolation (faster, requires structured LUT grid)
  - 'kdtree': K-nearest neighbors with inverse distance weighting (more flexible)
  - 'nearest': Single nearest neighbor lookup (fastest, no blending)
"""

from pathlib import Path
from itertools import product
import numpy as np
import xarray as xr
import pandas as pd
from scipy.spatial import cKDTree
import warnings
import os

# Configure dask to use synchronous scheduler for more predictable execution
import dask
dask.config.set(scheduler='synchronous')

# Scenarios per dask chunk. One chunk for the whole LUT means every read, even of a single
# cell, first loads the full variable (4.9 GB for LUT v005).
LUT_CHUNK = 64


# =============================================================================
# Cache of the small per-LUT results that need a scan of a full variable
# =============================================================================

def _lut_cached(ds, key, compute):
    """compute() once per LUT file, then read it back from <LUT>.cache.npz beside the netCDF.

    Wind per scenario, the mean depth map and the LUT Hs at the query cell each scan a whole
    variable (GBs), but never change for a given file. The cache belongs to one file size and
    modification time and is rebuilt when either differs. Without a usable file or a writable
    folder this simply computes.
    """
    src = Path(str(ds.encoding.get('source', ''))) if ds is not None else Path('')
    if not src.is_file():
        return compute()
    st = src.stat()
    stamp = np.array([st.st_size, st.st_mtime_ns], dtype=np.int64)
    path = src.with_name(src.name + '.cache.npz')
    store = {}
    try:
        with np.load(path, allow_pickle=False) as z:
            if np.array_equal(z['stamp'], stamp):
                store = {k: z[k] for k in z.files}
    except FileNotFoundError:
        pass
    except Exception as e:                       # damaged cache: rebuild it
        print(f"  LUT cache not readable, rebuilding ({e})")
    if key in store:
        print(f"  '{key}' from LUT cache {path.name}")
        return store[key]
    value = np.asarray(compute())
    store.update({'stamp': stamp, key: value})
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")
    try:
        np.savez(tmp, **store)
        os.replace(tmp, path)                    # never leaves a half-written cache
        print(f"  '{key}' written to LUT cache {path.name}")
    except OSError as e:
        print(f"  LUT cache not written ({e})")
        tmp.unlink(missing_ok=True)
    return value


# =============================================================================
# LUT Parsing Functions
# =============================================================================

def parse_bcw(bcw_path: Path):
    """Parse a BCW file and return scenario features (Hs, Tp, Dir).

    Expects space/tab-separated columns: time, WaveHeight, Period, Direction[, DirSpreading].
    Only reads the first boundary location (stops at the second 'location' line).

    Returns: list of dicts: [{'hs':..., 'tp':..., 'dir':...}, ...]
    """
    lines = []
    found_first_location = False
    with open(bcw_path, 'r', encoding='utf-8') as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith('#') or ln.startswith('time-function'):
                continue
            # Track location lines - stop at second boundary (after first one)
            if ln.startswith('location'):
                if found_first_location:
                    print(f'  Stopping BCW parsing at second boundary: {ln[:50]}...')
                    break
                found_first_location = True
                continue
            parts = ln.split()
            if len(parts) >= 4:
                try:
                    time_off = float(parts[0])
                    hs = float(parts[1])
                    tp = float(parts[2])
                    direction = float(parts[3])
                    lines.append({'hs': hs, 'tp': tp, 'dir': direction})
                except ValueError:
                    continue

    return lines


# =============================================================================
# LUT NetCDF Introspection & Loading
# =============================================================================

def detect_lut_in_netcdf(ds: xr.Dataset):
    """Detect LUT scenario dimension name and a 3D map variable (scenario,y,x).
    Returns: scenario_dim, map_var_name, y_name, x_name
    """
    candidates = []
    for varname, var in ds.data_vars.items():
        if var.ndim == 3:
            dims = list(var.dims)
            candidates.append((varname, dims))
    if not candidates:
        raise RuntimeError('No 3D variable found in LUT netCDF. Please inspect the file variables.')
    for varname, dims in candidates:
        lname = varname.lower()
        if 'hs' in lname or 'wave' in lname:
            return dims[0], varname, dims[1], dims[2]
    varname, dims = candidates[0]
    return dims[0], varname, dims[1], dims[2]


def extract_wind_per_scenario(ds: xr.Dataset, n_scen: int):
    """Pull per-scenario wind speed (m/s) from SWAN netCDF windu/windv fields.

    Wind fields in SWAN LUT are stored as gridded (time, nmax, mmax) but are
    typically spatially uniform per scenario. We sample at the domain centre.

    Returns: ndarray of shape (n_scen,) with wind speed magnitude, or None if
    no windu/windv variables are present.
    """
    if 'windu' not in ds.data_vars or 'windv' not in ds.data_vars:
        print("  No windu/windv in LUT netCDF - cannot extract per-scenario wind")
        return None

    windu = ds['windu']
    windv = ds['windv']
    if windu.ndim != 3:
        print(f"  windu has unexpected ndim={windu.ndim}; skipping wind extraction")
        return None

    scen_dim = windu.dims[0]
    yname, xname = windu.dims[1], windu.dims[2]
    ny, nx = ds.sizes[yname], ds.sizes[xname]

    # Sample at domain centre - SWAN LUT wind is spatially uniform per scenario
    def _wind_speed():
        wu = np.asarray(windu.isel({yname: ny // 2, xname: nx // 2}).values).astype(float)
        wv = np.asarray(windv.isel({yname: ny // 2, xname: nx // 2}).values).astype(float)
        return np.sqrt(wu**2 + wv**2)

    wmag = _lut_cached(ds, 'wind_speed', _wind_speed)

    if wmag.size != n_scen:
        nuse = min(wmag.size, n_scen)
        wmag = wmag[:nuse]
        if wmag.size < n_scen:
            wmag = np.concatenate([wmag, np.full(n_scen - wmag.size, np.nan)])

    uniq = np.unique(np.round(wmag, 2))
    print(f"  Extracted per-scenario wind: {len(uniq)} unique speeds = {uniq.tolist()}")
    return wmag


def build_lut_from_dataset(ds: xr.Dataset, bcw_entries=None, lazy=True, include_wind=False):
    """Build LUT features and maps from a netCDF dataset.

    Args:
        ds: xarray Dataset (can be lazily loaded with dask chunks)
        bcw_entries: optional list of dicts with hs/tp/dir values
        lazy: if True, keep map data as lazy dask arrays (default)
        include_wind: if True, append wind speed (from netCDF windu/windv) as
            a 4th feature column. Result features shape becomes (n,4).

    Returns: lut_features (n,3) or (n,4), lut_maps_dict (role->DataArray or ndarray),
        lats, lons, grid_dims, tp_var_name, tp_is_mean_period
    """
    scenario_dim, map_var, ydim, xdim = detect_lut_in_netcdf(ds)
    print(f"Detected LUT map variable '{map_var}' with scenario dim '{scenario_dim}' and grid dims '{ydim}','{xdim}'")
    map_candidates = [v for v in ds.data_vars if getattr(ds[v], 'ndim', 0) == 3 and scenario_dim in ds[v].dims]
    if not map_candidates:
        raise RuntimeError('No 3D map variables found in LUT netCDF using the scenario dimension')
    n_scen = ds[map_candidates[0]].sizes[scenario_dim]

    # get lat/lon coordinates
    lat_coords = None
    lon_coords = None
    for c in ds.coords:
        if c.lower() in ('lat', 'latitude'):
            lat_coords = ds.coords[c].values
        if c.lower() in ('lon', 'longitude'):
            lon_coords = ds.coords[c].values
    if lat_coords is None and 'y' in ds.coords:
        lat_coords = ds.coords['y'].values
        print(f"  Using 'y' coordinate for latitude (shape: {lat_coords.shape})")
    if lon_coords is None and 'x' in ds.coords:
        lon_coords = ds.coords['x'].values
        print(f"  Using 'x' coordinate for longitude (shape: {lon_coords.shape})")
    if lat_coords is None:
        lat_coords = ds.coords[ydim].values if ydim in ds.coords else np.arange(ds.sizes[ydim])
        print(f"  Warning: Using dimension '{ydim}' as latitude (grid indices)")
    if lon_coords is None:
        lon_coords = ds.coords[xdim].values if xdim in ds.coords else np.arange(ds.sizes[xdim])
        print(f"  Warning: Using dimension '{xdim}' as longitude (grid indices)")

    is_curvilinear = lat_coords.ndim == 2
    if is_curvilinear:
        print(f"  Detected 2D coordinate arrays (curvilinear grid)")
        print(f"    Latitude range: [{np.nanmin(lat_coords):.4f}, {np.nanmax(lat_coords):.4f}]")
        print(f"    Longitude range: [{np.nanmin(lon_coords):.4f}, {np.nanmax(lon_coords):.4f}]")
    lats = lat_coords
    lons = lon_coords
    grid_dims = (ydim, xdim)

    # Classify map variables by role.
    # Priority for peak period: rtp/tps (spectral peak) >> tp >> period/tm*/mwp (mean periods)
    # Using a two-pass approach so high-priority matches can override low-priority ones.
    _ROLE_PRIORITY = {
        # role: list of substrings ordered best->worst
        'hs':  ['hsign', 'swh', 'hs', 'wave'],
        'tp':  ['rtp', 'tps', 'tp'],          # spectral peak period first
        'tp_fallback': ['period', 'mwp', 'rtm01', 'tm'],  # mean periods (lower priority)
        'dir': ['dir', 'direction', 'mwd'],
    }
    _ROLE_SCORES = {}  # varname -> (role, priority_score)
    for v in map_candidates:
        lname = v.lower()
        # Skip difference/delta variables
        if lname.startswith('d') and len(lname) > 3 and any(k in lname[1:] for k in ('hsign', 'rtm', 'period')):
            continue
        best_role = lname  # default: use variable name as role
        best_score = 9999
        for role, keywords in _ROLE_PRIORITY.items():
            actual_role = 'tp' if role == 'tp_fallback' else role
            for score, kw in enumerate(keywords):
                if kw in lname:
                    if score < best_score:
                        best_role = actual_role
                        best_score = score + (100 if role == 'tp_fallback' else 0)
                    break
        _ROLE_SCORES[v] = (best_role, best_score)

    # Assign roles: for each role, pick the variable with the lowest (best) score
    lut_maps_dict = {}
    _role_candidates = {}
    for v, (role, score) in _ROLE_SCORES.items():
        if role not in _role_candidates or score < _role_candidates[role][1]:
            _role_candidates[role] = (v, score)

    # Build the maps dict and print assignments
    for v in map_candidates:
        lname = v.lower()
        if lname.startswith('d') and len(lname) > 3 and any(k in lname[1:] for k in ('hsign', 'rtm', 'period')):
            print(f"  Skipping difference variable '{v}'")
            continue
        role, score = _ROLE_SCORES[v]
        is_best = (_role_candidates.get(role, (None,))[0] == v)
        if is_best and role not in lut_maps_dict:
            if lazy:
                lut_maps_dict[role] = ds[v]
                is_lazy_var = hasattr(ds[v].data, 'dask')
                print(f"  Detected variable '{v}' as role '{role}' (shape: {ds[v].shape}, lazy={is_lazy_var})")
            else:
                lut_maps_dict[role] = ds[v].values
                print(f"  Detected variable '{v}' as role '{role}' (shape: {ds[v].shape}, loaded to memory)")
        else:
            if role in ('hs', 'tp', 'dir') and not is_best:
                best_var = _role_candidates.get(role, ('?',))[0]
                print(f"  Skipping variable '{v}' (role '{role}' already assigned to '{best_var}')")
            else:
                # Non-core role: only skip if already assigned
                if role not in lut_maps_dict:
                    if lazy:
                        lut_maps_dict[role] = ds[v]
                        is_lazy_var = hasattr(ds[v].data, 'dask')
                        print(f"  Detected variable '{v}' as role '{role}' (shape: {ds[v].shape}, lazy={is_lazy_var})")
                    else:
                        lut_maps_dict[role] = ds[v].values
                        print(f"  Detected variable '{v}' as role '{role}' (shape: {ds[v].shape}, loaded to memory)")
                else:
                    print(f"  Skipping variable '{v}' (role '{role}' already assigned)")

    # Warn if a mean-period variable was chosen for 'tp' because no peak-period variable exists
    tp_var_chosen = _role_candidates.get('tp', (None,))[0]
    if tp_var_chosen is not None:
        tp_score = _role_candidates['tp'][1]
        if tp_score >= 100:
            print(f"  NOTE: Using '{tp_var_chosen}' as wave period - this is a MEAN period (Tm01/Tm02), "
                  f"typically 55-65% of the spectral peak period (Tp). "
                  f"For peak period, add 'rtp' or 'tps' output to your SWAN run.")

    # Validate required variables
    required = {'hs', 'tp', 'dir'}
    missing = required - set(lut_maps_dict.keys())
    if missing:
        raise RuntimeError(f"Missing required wave variables in LUT netCDF: {missing}. "
                         f"Found variables: {list(lut_maps_dict.keys())}.")

    # Build features array
    if bcw_entries is not None:
        if len(bcw_entries) != n_scen:
            warnings.warn(f'BCW supplied {len(bcw_entries)} entries but netCDF has {n_scen} scenarios. Will match min length.')
        nuse = min(len(bcw_entries), n_scen)

        features = np.zeros((nuse, 3), dtype=float)
        for i in range(nuse):
            features[i, 0] = bcw_entries[i]['hs']
            features[i, 1] = bcw_entries[i]['tp']
            features[i, 2] = bcw_entries[i]['dir']

        for k in list(lut_maps_dict.keys()):
            arr = lut_maps_dict[k]
            if hasattr(arr, 'isel'):
                lut_maps_dict[k] = arr.isel({arr.dims[0]: slice(0, nuse)})
            else:
                lut_maps_dict[k] = arr[:nuse, ...]
    else:
        hs_var = tp_var = dir_var = None
        for v in ds.data_vars:
            vn = v.lower()
            if scenario_dim in ds[v].dims:
                if any(k in vn for k in ('hs', 'swh', 'waveheight', 'wave_height')) and hs_var is None:
                    hs_var = v
                if any(k in vn for k in ('tp', 'period')) and tp_var is None:
                    tp_var = v
                if any(k in vn for k in ('dir', 'direction')) and dir_var is None:
                    dir_var = v
        if hs_var and tp_var and dir_var:
            hs = ds[hs_var].values
            tp = ds[tp_var].values
            dr = ds[dir_var].values
            nuse = min(n_scen, hs.shape[0], tp.shape[0], dr.shape[0])
            features = np.vstack([hs[:nuse], tp[:nuse], dr[:nuse]]).T
            for k in list(lut_maps_dict.keys()):
                arr = lut_maps_dict[k]
                if hasattr(arr, 'isel'):
                    lut_maps_dict[k] = arr.isel({arr.dims[0]: slice(0, nuse)})
                else:
                    lut_maps_dict[k] = arr[:nuse, ...]
        else:
            raise RuntimeError('No bcw and no per-scenario hs/tp/dir variables found in netCDF.')

    # Optionally append per-scenario wind speed as 4th feature column
    if include_wind:
        wnd = extract_wind_per_scenario(ds, n_scen=features.shape[0])
        if wnd is None:
            raise RuntimeError("include_wind=True but no windu/windv variables found in LUT netCDF")
        wnd = wnd[:features.shape[0]]
        features = np.column_stack([features, wnd.astype(float)])
        print(f"  Built 4D features (Hs, Tp, Dir, Wnd): shape={features.shape}")
    else:
        print(f"  Built 3D features (Hs, Tp, Dir): shape={features.shape}")

    # Record which variable name was chosen for 'tp' (for downstream diagnostics)
    tp_var_chosen_name = _role_candidates.get('tp', (None,))[0]
    tp_is_mean_period = False
    if tp_var_chosen_name is not None:
        tp_lname = tp_var_chosen_name.lower()
        # Mean-period variables: period, tm01, tm02, tmm10, mwp, rtm01
        tp_is_mean_period = any(k in tp_lname for k in ('period', 'tm0', 'tmm', 'mwp', 'rtm01'))

    return features, lut_maps_dict, lats, lons, grid_dims, tp_var_chosen_name, tp_is_mean_period


# =============================================================================
# Grid-Based Linear Interpolation
# =============================================================================

def build_lut_grid_indices(lut_features):
    """Build grid structure from LUT features for grid-based interpolation.

    Generalised to N axes. Extracts unique values per axis and creates
    a mapping from N-tuple-of-indices -> scenario index.

    For 3D features the axes are (Hs, Tp, Dir). For 4D, (Hs, Tp, Dir, Wnd).

    Round-trips numerical jitter: each axis value is rounded so that near-duplicate
    floats (e.g. 7.0000001 vs 7.0000002) collapse to a single grid level.
    """
    n, d = lut_features.shape
    decimals = [3, 3, 3, 3, 3]  # default rounding per axis (Hs, Tp, Dir, Wnd, ...)
    axes_vals = []
    rounded_features = np.empty_like(lut_features)
    for ax in range(d):
        col_round = np.round(lut_features[:, ax], decimals[ax] if ax < len(decimals) else 3)
        rounded_features[:, ax] = col_round
        axes_vals.append(np.sort(np.unique(col_round)))

    scenario_grid = {}
    for i in range(n):
        key = tuple(int(np.searchsorted(axes_vals[ax], rounded_features[i, ax])) for ax in range(d))
        scenario_grid[key] = i

    out = {
        'axes_vals': axes_vals,
        'scenario_grid': scenario_grid,
        'n_dims': d,
    }
    # Backward-compat aliases for 3D callers
    out['hs_vals'] = axes_vals[0]
    out['tp_vals'] = axes_vals[1] if d >= 2 else np.array([])
    out['dir_vals'] = axes_vals[2] if d >= 3 else np.array([])
    if d >= 4:
        out['wnd_vals'] = axes_vals[3]
    return out


def get_bounds_and_weight(val, vals_arr):
    """Find lower/upper indices and interpolation weight for a value.

    Always returns two distinct indices when possible, so that
    interpolation spans two grid levels even at boundaries.
    """
    n = len(vals_arr) - 1
    if n == 0:
        return 0, 0, 0.0
    if val <= vals_arr[0]:
        return 0, 1, 0.0
    if val >= vals_arr[-1]:
        return n - 1, n, 1.0
    idx_upper = int(np.searchsorted(vals_arr, val))
    idx_lower = idx_upper - 1
    v_lower = vals_arr[idx_lower]
    v_upper = vals_arr[idx_upper]
    weight = (val - v_lower) / (v_upper - v_lower)
    return idx_lower, idx_upper, weight


def get_dir_bounds_and_weight(val, dir_arr):
    """Handle circular direction interpolation."""
    val = val % 360
    n = len(dir_arr)
    if n <= 1:
        return 0, 0, 0.0
    steps = np.diff(dir_arr)
    max_step = steps.max() if len(steps) > 0 else 360.0
    wrap_gap = (dir_arr[0] + 360.0) - dir_arr[-1]
    if wrap_gap <= max_step and wrap_gap > 0:
        if val > dir_arr[-1] or val < dir_arr[0]:
            dist_from_last = (val - dir_arr[-1]) % 360.0
            weight = dist_from_last / wrap_gap
            return n - 1, 0, weight
    return get_bounds_and_weight(val, dir_arr)


def interpolate_maps_linear(lut_features, lut_maps_dict, query_features, diag=False, output_dir=None):
    """Grid-based N-linear interpolation of LUT maps with KDTree fallback.

    For each query point, finds the bounding grid cells along each feature axis
    and does N-linear interpolation between 2^N corners. Direction (axis 2) is
    handled circularly. The wind axis (axis 3, when present) is treated as a
    standard linear axis.

    When the bounding box for a query has any missing scenarios (sparse LUT),
    the routine falls back to KDTree IDW for that single query point so the
    output is never NaN due to design sparseness.

    Args:
        lut_features: (n, D) - D = 3 (Hs, Tp, Dir) or 4 (Hs, Tp, Dir, Wnd)
        lut_maps_dict: dict of role -> DataArray or ndarray (n, ny, nx)
        query_features: (m, D) - same dimensionality as lut_features
        output_dir: optional path for diagnostics (missing conditions report)

    Returns: dict role -> maps_out (m, ny, nx) as numpy arrays
    """
    if lut_features.shape[1] != query_features.shape[1]:
        raise ValueError(
            f"LUT features have {lut_features.shape[1]} dims but query has "
            f"{query_features.shape[1]} dims; they must match."
        )

    grid = build_lut_grid_indices(lut_features)
    axes_vals = grid['axes_vals']
    scenario_grid = grid['scenario_grid']
    n_dims = grid['n_dims']

    axis_names = ['Hs', 'Tp', 'Dir', 'Wnd'][:n_dims] if n_dims <= 4 else [f'ax{i}' for i in range(n_dims)]
    axis_units = ['m', 's', 'deg', 'm/s'][:n_dims] if n_dims <= 4 else [''] * n_dims

    n_expected = 1
    for av in axes_vals:
        n_expected *= len(av)
    n_actual = len(scenario_grid)
    grid_complete = (n_actual == n_expected)

    parts = [
        f"{name}={len(av)} values "
        f"[{av.min():.2f}-{av.max():.2f}{unit}]"
        for name, unit, av in zip(axis_names, axis_units, axes_vals)
    ]
    print(f"  LUT grid ({n_dims}D): " + ", ".join(parts))
    print(f"  Grid completeness: {n_actual}/{n_expected} scenarios ({100*n_actual/n_expected:.0f}%)")
    if not grid_complete:
        print(f"  Sparse grid detected - per-query KDTree fallback will be used for missing-corner cells")

        # Generate list of missing conditions and save to file
        if output_dir is not None:
            missing_conditions = []
            for key in product(*[range(len(av)) for av in axes_vals]):
                if key not in scenario_grid:
                    vals = tuple(float(axes_vals[ax][key[ax]]) for ax in range(n_dims))
                    missing_conditions.append(vals)

            missing_file = Path(output_dir) / "lut_missing_conditions.txt"
            missing_file.parent.mkdir(parents=True, exist_ok=True)
            with open(missing_file, 'w') as f:
                f.write(f"LUT Missing Conditions Report ({n_dims}D)\n")
                f.write(f"{'='*60}\n\n")
                f.write(f"Grid completeness: {n_actual}/{n_expected} scenarios ({100*n_actual/n_expected:.0f}%)\n")
                f.write(f"Missing conditions: {len(missing_conditions)}\n\n")
                f.write(f"LUT parameter ranges:\n")
                for name, unit, av in zip(axis_names, axis_units, axes_vals):
                    f.write(f"  {name}: {av.min():.2f} - {av.max():.2f} {unit} ({len(av)} values)\n")
                f.write(f"\n{'='*60}\n")
                f.write(f"Missing Conditions List:\n")
                f.write(f"{'='*60}\n\n")
                header = " ".join(f"{name+' ['+unit+']':>12}" for name, unit in zip(axis_names, axis_units))
                f.write(header + "\n")
                f.write(" ".join(["-"*12]*n_dims) + "\n")
                for vals in missing_conditions:
                    f.write(" ".join(f"{v:>12.2f}" for v in vals) + "\n")
            print(f"  Saved missing conditions list to: {missing_file}")
    else:
        print(f"  Grid is COMPLETE - every {n_dims}D corner is populated, no NaN expected.")

    m = query_features.shape[0]

    # Pre-build KDTree for fallback over the full LUT (in normalized feature space)
    fallback_feat_vec = build_feature_vector_nd(lut_features)
    fallback_tree = cKDTree(fallback_feat_vec)
    k_fallback = min(2 ** n_dims, lut_features.shape[0])

    # Pre-compute per-axis bounds and per-query corner contributions
    scenarios_needed = set()
    query_specs = []   # list of (mode, payload)
    nan_input = []
    n_fallback = 0

    for i in range(m):
        if np.any(np.isnan(query_features[i])):
            query_specs.append(('nan', None))
            nan_input.append(True)
            continue
        nan_input.append(False)

        # Per-axis bounds: (lo, hi, w_hi)
        per_axis = []
        for ax in range(n_dims):
            v = float(query_features[i, ax])
            if ax == 2:  # direction: circular
                lo, hi, w = get_dir_bounds_and_weight(v, axes_vals[ax])
            else:
                lo, hi, w = get_bounds_and_weight(v, axes_vals[ax])
            per_axis.append((lo, hi, w))

        # Build 2^N corner list with weights
        corners = []
        all_present = True
        for combo in product(*[(0, 1) for _ in range(n_dims)]):
            key = tuple(per_axis[ax][combo[ax]] for ax in range(n_dims))  # (lo or hi) per axis
            weight = 1.0
            for ax in range(n_dims):
                w = per_axis[ax][2]
                weight *= (1.0 - w) if combo[ax] == 0 else w
            if key in scenario_grid:
                corners.append((scenario_grid[key], weight))
            else:
                all_present = False

        if all_present and corners:
            for scen_idx, _ in corners:
                scenarios_needed.add(scen_idx)
            query_specs.append(('linear', corners))
        else:
            # Fall back to KDTree IDW for this query point
            qv = build_feature_vector_nd(query_features[i:i+1])
            try:
                d_arr, idx_arr = fallback_tree.query(qv, k=k_fallback, workers=-1)
            except TypeError:
                d_arr, idx_arr = fallback_tree.query(qv, k=k_fallback)
            d_arr = np.atleast_2d(d_arr)
            idx_arr = np.atleast_2d(idx_arr).astype(int)
            d_clip = np.maximum(d_arr[0], 1e-6)
            w = 1.0 / d_clip
            w = w / w.sum()
            kd_corners = list(zip(idx_arr[0].tolist(), w.tolist()))
            for scen_idx, _ in kd_corners:
                scenarios_needed.add(scen_idx)
            query_specs.append(('kdtree', kd_corners))
            n_fallback += 1

    if n_fallback > 0:
        print(f"  KDTree fallback used for {n_fallback}/{m} timesteps "
              f"(query bounding-box had missing corners)")

    scenarios_needed = sorted(scenarios_needed)
    print(f"  Need {len(scenarios_needed)} unique scenarios for interpolation")
    scen_map = {orig: new for new, orig in enumerate(scenarios_needed)}

    out_dict = {}
    for role, lut_maps in lut_maps_dict.items():
        print(f"  Loading '{role}' ({len(scenarios_needed)} scenarios)...")

        if hasattr(lut_maps, 'chunks') and lut_maps.chunks is not None:
            scenario_dim = lut_maps.dims[0]
            subset = lut_maps.isel({scenario_dim: scenarios_needed}).load()
            maps_data = np.asarray(subset.values)
            del subset
        elif hasattr(lut_maps, 'values'):
            maps_data = lut_maps.values[scenarios_needed]
        else:
            maps_data = np.asarray(lut_maps)[scenarios_needed]

        ny, nx = maps_data.shape[1], maps_data.shape[2]
        out = np.full((m, ny, nx), np.nan, dtype=np.float32)

        for i in range(m):
            mode, payload = query_specs[i]
            if mode == 'nan':
                continue
            result = np.zeros((ny, nx), dtype=np.float64)
            total_weight = 0.0
            for scen_idx, weight in payload:
                local_idx = scen_map[scen_idx]
                result += weight * maps_data[local_idx]
                total_weight += weight
            if total_weight > 0:
                out[i] = result / total_weight

        valid_input = np.array([not ni for ni in nan_input])
        nan_output = np.isnan(out[:, 0, 0]) & valid_input
        n_nan = int(nan_output.sum())
        if n_nan > 0:
            print(f"    WARNING: {n_nan} timesteps still have NaN after interpolation")

        out_dict[role] = out
        del maps_data
        print(f"    Done")

    return out_dict


def rekey_query_hs(lut_features, hs_at_query_cell, query_features):
    """Re-key the query Hs so the LUT reproduces the forcing Hs at the offshore cell.

    The LUT is keyed on the Hs imposed at the SWAN boundary (BCW), but the Hs
    SWAN actually delivers at the offshore query cell can differ from it (e.g.
    sheltering, low-steepness scenarios). For each query row, at its
    (Tp, Dir[, Wnd]) the 1-D relation BCW-Hs -> LUT-Hs-at-query-cell is built
    along the Hs axis and inverted, so the returned Hs is the BCW Hs whose LUT
    result at the query cell equals the forcing Hs.

    Args:
        lut_features: (n, D) LUT features (Hs first, then Tp, Dir[, Wnd])
        hs_at_query_cell: (n,) the LUT's own Hs at the offshore query cell for
            every scenario (see lut_values_at_point)
        query_features: (m, D) query features; column 0 is the target Hs

    Returns: (new_query_features (m, D) copy, diagnostics dict with
        n_rekeyed, n_skipped, n_rows, mean_ratio = mean(new Hs / old Hs))
    """
    lut_features = np.asarray(lut_features, dtype=float)
    query_features = np.asarray(query_features, dtype=float)
    hs_cell = np.asarray(hs_at_query_cell, dtype=float)
    if lut_features.shape[1] != query_features.shape[1]:
        raise ValueError(
            f"LUT features have {lut_features.shape[1]} dims but query has "
            f"{query_features.shape[1]} dims; they must match."
        )
    if hs_cell.shape != (lut_features.shape[0],):
        raise ValueError(
            f"hs_at_query_cell has shape {hs_cell.shape}; expected ({lut_features.shape[0]},)."
        )

    grid = build_lut_grid_indices(lut_features)
    axes_vals = grid['axes_vals']
    scenario_grid = grid['scenario_grid']
    n_dims = grid['n_dims']
    hs_axis = axes_vals[0]

    out = query_features.copy()
    n_rekeyed = 0
    ratios = []
    for i in range(query_features.shape[0]):
        row = query_features[i]
        if np.any(np.isnan(row)):
            continue

        # Bounds and weights on the non-Hs axes, exactly as in interpolate_maps_linear
        per_axis = []
        for ax in range(1, n_dims):
            if ax == 2:
                per_axis.append(get_dir_bounds_and_weight(float(row[ax]), axes_vals[ax]))
            else:
                per_axis.append(get_bounds_and_weight(float(row[ax]), axes_vals[ax]))

        hs_keys, hs_vals = [], []
        for k, hs_level in enumerate(hs_axis):
            total, acc, complete = 0.0, 0.0, True
            for combo in product(*[(0, 1) for _ in per_axis]):
                key = (k,) + tuple(per_axis[a][combo[a]] for a in range(len(per_axis)))
                weight = 1.0
                for a, c in enumerate(combo):
                    w = per_axis[a][2]
                    weight *= (1.0 - w) if c == 0 else w
                idx = scenario_grid.get(key)
                if idx is None or not np.isfinite(hs_cell[idx]):
                    complete = False
                    break
                acc += weight * hs_cell[idx]
                total += weight
            if complete and total > 0:
                hs_keys.append(float(hs_level))
                hs_vals.append(acc / total)

        if len(hs_keys) < 2:
            continue
        hs_keys = np.asarray(hs_keys)
        # Make the relation non-decreasing so np.interp can invert it
        hs_vals = np.maximum.accumulate(np.asarray(hs_vals))
        new_hs = float(np.interp(row[0], hs_vals, hs_keys))
        new_hs = float(np.clip(new_hs, hs_axis[0], hs_axis[-1]))
        out[i, 0] = new_hs
        n_rekeyed += 1
        if row[0] > 0:
            ratios.append(new_hs / row[0])

    diag = {
        'n_rows': int(query_features.shape[0]),
        'n_rekeyed': n_rekeyed,
        'n_skipped': int(query_features.shape[0]) - n_rekeyed,
        'mean_ratio': float(np.mean(ratios)) if ratios else float('nan'),
    }
    return out, diag


# =============================================================================
# KDTree-Based Interpolation
# =============================================================================

def build_feature_vector(hs, tp, dir_deg,
                         hs_weight=2.0, dir_weight=1.5, tp_weight=1.0):
    """Convert (hs, tp, dir_deg) into weighted vector for KDTree matching.

    Feature importance order: Hs > Direction > Tp

    Normalization constants (hs/3.0, tp/8.0) are tuned for typical
    tropical Pacific reef conditions (Hs 0-6m, Tp 5-16s).

    Direction is encoded as (cos, sin) to correctly handle circularity.
    """
    rad = np.deg2rad(dir_deg)
    hs_norm = np.asarray(hs) / 3.0
    tp_norm = np.asarray(tp) / 8.0

    return np.column_stack([
        hs_norm * hs_weight,
        tp_norm * tp_weight,
        np.cos(rad) * dir_weight,
        np.sin(rad) * dir_weight
    ])


def build_feature_vector_nd(features,
                            hs_weight=2.0, tp_weight=1.0,
                            dir_weight=1.5, wnd_weight=1.0,
                            hs_norm=3.0, tp_norm=8.0, wnd_norm=10.0):
    """Generalised weighted feature vector for KDTree matching (3D or 4D).

    Args:
        features: ndarray of shape (n,3) or (n,4) - (Hs, Tp, Dir [, Wnd])

    Direction is encoded circularly as (cos, sin). Wind is normalised by
    wnd_norm (default 10 m/s, typical trade-wind range).
    """
    features = np.atleast_2d(np.asarray(features, dtype=float))
    d = features.shape[1]
    rad = np.deg2rad(features[:, 2])
    cols = [
        features[:, 0] / hs_norm * hs_weight,
        features[:, 1] / tp_norm * tp_weight,
        np.cos(rad) * dir_weight,
        np.sin(rad) * dir_weight,
    ]
    if d >= 4:
        cols.append(features[:, 3] / wnd_norm * wnd_weight)
    return np.column_stack(cols)


def interpolate_maps_kdtree(lut_features, lut_maps_dict, query_features, k=4, eps=1e-6, diag=False):
    """K-nearest neighbors interpolation of LUT maps using inverse distance weighting.

    Uses weighted KDTree matching with normalized features.
    Feature importance: Hs (2.0) > Direction (1.5) > Tp (1.0)

    Handles NaN in query features by outputting NaN for those timesteps.

    Args:
        lut_features: (n, 3) - hs, tp, dir
        lut_maps_dict: dict of role -> DataArray or ndarray (n, ny, nx)
        query_features: (m, 3) - hs, tp, dir
        k: number of nearest neighbors (default 4)
        eps: small value to avoid division by zero

    Returns: dict role -> maps_out (m, ny, nx) as numpy arrays
    """
    m_total = query_features.shape[0]

    # Identify valid (non-NaN) query rows
    nan_mask = np.any(np.isnan(query_features), axis=1)
    valid_mask = ~nan_mask
    n_nan = nan_mask.sum()
    if n_nan > 0:
        print(f"  {n_nan}/{m_total} query timesteps have NaN features  - will output NaN for those")
    valid_query = query_features[valid_mask]

    if valid_query.shape[0] == 0:
        # All queries are NaN  - return NaN arrays
        print(f"  WARNING: All query features are NaN  - returning NaN output")
        out_dict = {}
        for role, lut_maps in lut_maps_dict.items():
            if hasattr(lut_maps, 'shape'):
                ny, nx = lut_maps.shape[1], lut_maps.shape[2]
            else:
                ny, nx = np.asarray(lut_maps).shape[1], np.asarray(lut_maps).shape[2]
            out_dict[role] = np.full((m_total, ny, nx), np.nan, dtype=np.float32)
        return out_dict

    d_lut = lut_features.shape[1]
    d_qry = valid_query.shape[1]
    if d_lut != d_qry:
        raise ValueError(f"LUT features {d_lut}D vs query {d_qry}D - must match")

    print(f"  Using weighted N-D features ({d_lut}D incl. wind={'yes' if d_lut >= 4 else 'no'})")
    lut_feat_vec = build_feature_vector_nd(lut_features)
    q_feat_vec = build_feature_vector_nd(valid_query)

    tree = cKDTree(lut_feat_vec)
    n_lut = lut_feat_vec.shape[0]
    if k > n_lut:
        warnings.warn(f'requested k={k} > number of LUT entries {n_lut}; reducing k to {n_lut}')
        k_use = int(n_lut)
    else:
        k_use = int(k)

    m = q_feat_vec.shape[0]

    try:
        dists, idxs = tree.query(q_feat_vec, k=k_use, n_jobs=-1)
    except TypeError:
        try:
            dists, idxs = tree.query(q_feat_vec, k=k_use, workers=-1)
        except TypeError:
            dists, idxs = tree.query(q_feat_vec, k=k_use)

    if k_use == 1:
        dists = np.atleast_1d(dists)[:, None]
        idxs = np.atleast_1d(idxs)[:, None]
    if idxs.ndim == 1:
        idxs = idxs[:, None]
    if dists.ndim == 1:
        dists = dists[:, None]

    actual_k = idxs.shape[1]
    if actual_k != k_use:
        warnings.warn(f'KDTree.query returned {actual_k} neighbors but expected {k_use}; using {actual_k}')
        k_use = actual_k
        dists = dists[:, :k_use]
        idxs = idxs[:, :k_use]

    if diag:
        print(f'Interpolation: n_lut={n_lut}, n_query={m}, k_use={k_use}')

    dists = np.maximum(dists, eps)
    weights = 1.0 / dists
    weights = weights / weights.sum(axis=1, keepdims=True)

    out_dict = {}
    chunk_size = 1000
    n_chunks = (m + chunk_size - 1) // chunk_size

    all_unique_idxs = np.unique(idxs.flatten())
    print(f"  Will load {len(all_unique_idxs)} unique scenarios (out of {n_lut} total) for interpolation")

    global_idx_map = {orig: new for new, orig in enumerate(all_unique_idxs)}
    idxs_remapped = np.vectorize(global_idx_map.get)(idxs)

    for role, lut_maps in lut_maps_dict.items():
        is_lazy = False
        if hasattr(lut_maps, 'chunks') and lut_maps.chunks is not None:
            is_lazy = True
        elif hasattr(lut_maps, 'data') and hasattr(lut_maps.data, 'dask'):
            is_lazy = True

        if is_lazy:
            print(f"  Loading '{role}' from disk (only {len(all_unique_idxs)} needed scenarios)...")
            ny, nx = lut_maps.shape[1], lut_maps.shape[2]
            scenario_dim = lut_maps.dims[0]
            subset = lut_maps.isel({scenario_dim: all_unique_idxs})
            subset = subset.load()
            lut_maps_loaded = np.asarray(subset.values)
            del subset
            print(f"    Loaded {lut_maps_loaded.shape} into memory, processing {n_chunks} chunks...")
        else:
            if hasattr(lut_maps, 'values'):
                lut_maps_np = lut_maps.values
            else:
                lut_maps_np = np.asarray(lut_maps)
            ny, nx = lut_maps_np.shape[1], lut_maps_np.shape[2]
            lut_maps_loaded = lut_maps_np[all_unique_idxs]
            print(f"  Processing '{role}' ({n_chunks} chunks)...")

        # Initialize full output with NaN (NaN timesteps stay NaN)
        out_full = np.full((m_total, ny, nx), np.nan, dtype=np.float32)

        # Compute valid timesteps only
        out_valid = np.zeros((m, ny, nx), dtype=float)

        chunk_num = 0
        for start_idx in range(0, m, chunk_size):
            chunk_num += 1
            if chunk_num % 10 == 0 or chunk_num == n_chunks:
                print(f"    Chunk {chunk_num}/{n_chunks}...", end='\r')
            end_idx = min(m, start_idx + chunk_size)
            idxs_chunk = idxs_remapped[start_idx:end_idx]
            w_chunk = weights[start_idx:end_idx]
            maps_sel = lut_maps_loaded[idxs_chunk]
            out_chunk = (w_chunk[..., None, None] * maps_sel).sum(axis=1)
            out_valid[start_idx:end_idx] = out_chunk

        print()

        # Place valid results back into full output
        out_full[valid_mask] = out_valid
        out_dict[role] = out_full
        del lut_maps_loaded

    return out_dict


# =============================================================================
# Nearest-Neighbor Interpolation
# =============================================================================

def interpolate_maps_nearest(lut_features, lut_maps_dict, query_features, diag=False):
    """Nearest-neighbor interpolation of LUT maps using KDTree.

    For each query point, finds the single closest LUT scenario based on
    weighted feature distance and uses that scenario's map directly.

    Handles NaN in query features by outputting NaN for those timesteps.

    Args:
        lut_features: (n, 3) - hs, tp, dir
        lut_maps_dict: dict of role -> DataArray or ndarray (n, ny, nx)
        query_features: (m, 3) - hs, tp, dir

    Returns: dict role -> maps_out (m, ny, nx) as numpy arrays
    """
    m_total = query_features.shape[0]

    # Identify valid (non-NaN) query rows
    nan_mask = np.any(np.isnan(query_features), axis=1)
    valid_mask = ~nan_mask
    n_nan = nan_mask.sum()
    if n_nan > 0:
        print(f"  {n_nan}/{m_total} query timesteps have NaN features - will output NaN for those")
    valid_query = query_features[valid_mask]

    if valid_query.shape[0] == 0:
        print(f"  WARNING: All query features are NaN - returning NaN output")
        out_dict = {}
        for role, lut_maps in lut_maps_dict.items():
            if hasattr(lut_maps, 'shape'):
                ny, nx = lut_maps.shape[1], lut_maps.shape[2]
            else:
                ny, nx = np.asarray(lut_maps).shape[1], np.asarray(lut_maps).shape[2]
            out_dict[role] = np.full((m_total, ny, nx), np.nan, dtype=np.float32)
        return out_dict

    # Build weighted feature vectors (3D or 4D)
    if lut_features.shape[1] != valid_query.shape[1]:
        raise ValueError(
            f"LUT features {lut_features.shape[1]}D vs query {valid_query.shape[1]}D - must match"
        )
    lut_feat_vec = build_feature_vector_nd(lut_features)
    q_feat_vec = build_feature_vector_nd(valid_query)

    tree = cKDTree(lut_feat_vec)

    try:
        dists, idxs = tree.query(q_feat_vec, k=1, workers=-1)
    except TypeError:
        dists, idxs = tree.query(q_feat_vec, k=1)

    idxs = np.atleast_1d(idxs)
    dists = np.atleast_1d(dists)

    m = len(idxs)
    all_unique_idxs = np.unique(idxs)
    print(f"  Will load {len(all_unique_idxs)} unique scenarios (out of {lut_feat_vec.shape[0]} total)")

    global_idx_map = {orig: new for new, orig in enumerate(all_unique_idxs)}
    idxs_remapped = np.vectorize(global_idx_map.get)(idxs)

    if diag:
        print(f"  Nearest-neighbor distances: min={dists.min():.4f}, max={dists.max():.4f}, "
              f"mean={dists.mean():.4f}")

    out_dict = {}
    for role, lut_maps in lut_maps_dict.items():
        is_lazy = False
        if hasattr(lut_maps, 'chunks') and lut_maps.chunks is not None:
            is_lazy = True
        elif hasattr(lut_maps, 'data') and hasattr(lut_maps.data, 'dask'):
            is_lazy = True

        if is_lazy:
            print(f"  Loading '{role}' from disk (only {len(all_unique_idxs)} needed scenarios)...")
            ny, nx = lut_maps.shape[1], lut_maps.shape[2]
            scenario_dim = lut_maps.dims[0]
            subset = lut_maps.isel({scenario_dim: all_unique_idxs}).load()
            lut_maps_loaded = np.asarray(subset.values)
            del subset
        else:
            if hasattr(lut_maps, 'values'):
                lut_maps_np = lut_maps.values
            else:
                lut_maps_np = np.asarray(lut_maps)
            ny, nx = lut_maps_np.shape[1], lut_maps_np.shape[2]
            lut_maps_loaded = lut_maps_np[all_unique_idxs]

        # Initialize full output with NaN
        out_full = np.full((m_total, ny, nx), np.nan, dtype=np.float32)

        # Assign nearest scenario maps for valid timesteps
        out_valid = lut_maps_loaded[idxs_remapped]
        out_full[valid_mask] = out_valid

        out_dict[role] = out_full
        del lut_maps_loaded
        print(f"    '{role}' done")

    return out_dict


# =============================================================================
# NetCDF Output
# =============================================================================

def save_output_netcdf(out_path: Path, times, maps_dict, lats, lons, grid_dims=None, convert_dir_to_nautical=True):
    """Save interpolated LUT maps to a netCDF file.

    Args:
        out_path: output file path
        times: datetime array
        maps_dict: dict of role -> ndarray (n_times, ny, nx)
        lats, lons: coordinate arrays (1D or 2D for curvilinear)
        grid_dims: tuple of dimension names (ydim, xdim)
        convert_dir_to_nautical: convert direction from SWAN Cartesian to Nautical FROM
    """
    if out_path.exists():
        try:
            os.remove(out_path)
            print(f"  Removed existing file: {out_path}")
        except PermissionError:
            backup_path = out_path.with_suffix('.nc.bak')
            print(f"  Warning: Cannot remove {out_path} (file locked?), writing to {backup_path}")
            out_path = backup_path
            if out_path.exists():
                os.remove(out_path)

    ds = xr.Dataset()
    required_vars = {'hs': ('Hs', 'm', 'Significant wave height (LUT interpolated)'),
                     'tp': ('Tp', 's', 'Mean wave period (LUT interpolated)'),
                     'dir': ('Dir', 'degrees', 'Mean wave direction (LUT interpolated)')}

    is_curvilinear = lats.ndim == 2
    if grid_dims is None:
        grid_dims = ('y', 'x') if is_curvilinear else ('lat', 'lon')

    for role, maps in maps_dict.items():
        if role in required_vars:
            name, units, long_name = required_vars[role]

            if role == 'dir' and convert_dir_to_nautical:
                maps_converted = (270.0 - maps) % 360.0
                print(f'  Converting direction from Cartesian to Nautical FROM convention')
                data_to_save = maps_converted
            else:
                data_to_save = maps

            if is_curvilinear:
                da = xr.DataArray(
                    data_to_save,
                    dims=['time', grid_dims[0], grid_dims[1]],
                    coords={
                        'time': times,
                        'lat': ([grid_dims[0], grid_dims[1]], lats),
                        'lon': ([grid_dims[0], grid_dims[1]], lons),
                    }
                )
                da.coords['lat'].attrs = {'units': 'degrees_north', 'long_name': 'latitude'}
                da.coords['lon'].attrs = {'units': 'degrees_east', 'long_name': 'longitude'}
            else:
                da = xr.DataArray(data_to_save, coords={'time': times, 'lat': lats, 'lon': lons}, dims=['time', 'lat', 'lon'])

            ds[name] = da
            ds[name].attrs = {'units': units, 'long_name': long_name}
            if role == 'dir' and convert_dir_to_nautical:
                ds[name].attrs['convention'] = 'Nautical FROM convention (0\u00b0=North, 90\u00b0=East)'

    ds.attrs['grid_type'] = 'curvilinear' if is_curvilinear else 'rectilinear'
    ds.to_netcdf(out_path)
    print(f'Wrote output NetCDF: {out_path} with variables: {list(ds.data_vars.keys())}')


# =============================================================================
# Point Extraction
# =============================================================================

def extract_timeseries_at_point(maps_dict, forcing_data, times, lats, lons, target_lat, target_lon, convert_dir_to_nautical=True):
    """Extract time series at a specific lat/lon point from the output maps and forcing.

    Args:
        maps_dict: dict of role -> ndarray (n_times, ny, nx)
        forcing_data: dict with 'hs', 'tp', 'dir' arrays (offshore forcing)
        times: datetime array
        lats, lons: coordinate arrays
        target_lat, target_lon: extraction point
        convert_dir_to_nautical: convert LUT output direction from Cartesian to Nautical

    Returns: dict with 'forcing' and 'output' time series
    """
    is_curvilinear = lats.ndim == 2

    if is_curvilinear:
        dist = (lats - target_lat)**2 + (lons - target_lon)**2
        min_idx = np.unravel_index(np.nanargmin(dist), dist.shape)
        lat_idx, lon_idx = min_idx
        actual_lat = lats[lat_idx, lon_idx]
        actual_lon = lons[lat_idx, lon_idx]
    else:
        lat_idx = np.argmin(np.abs(lats - target_lat))
        lon_idx = np.argmin(np.abs(lons - target_lon))
        actual_lat = lats[lat_idx]
        actual_lon = lons[lon_idx]

    print(f"\nExtracting time series at point:")
    print(f"  Target: ({target_lat:.4f}\u00b0N, {target_lon:.4f}\u00b0E)")
    print(f"  Nearest grid point: ({actual_lat:.4f}\u00b0N, {actual_lon:.4f}\u00b0E)")

    result = {
        'times': times,
        'lat': actual_lat,
        'lon': actual_lon,
        'forcing': {},
        'output': {}
    }

    for var in ['hs', 'tp', 'dir']:
        if var in forcing_data:
            result['forcing'][var] = forcing_data[var]

    for var in ['hs', 'tp', 'dir']:
        if var in maps_dict:
            ts = maps_dict[var][:, lat_idx, lon_idx]
            if var == 'dir' and convert_dir_to_nautical:
                ts = (270.0 - ts) % 360.0
            result['output'][var] = ts

    return result


# =============================================================================
# High-Level Wrapper Functions (Public API for beware-ews integration)
# =============================================================================

def load_lut(lut_nc_path, bcw_path=None, include_wind=False):
    """Load and prepare a LUT for repeated queries.

    Parameters
    ----------
    lut_nc_path : str, Path, or list of those
        Path to LUT netCDF file (e.g., wavm-waves-D41_200-400_m.nc). A list
        loads a multi-part LUT: the parts are concatenated along the scenario
        dimension (lazily) in the order given.
    bcw_path : str, Path, or list of those, optional
        Path to BCW file defining LUT scenario features (Hs, Tp, Dir). For a
        multi-part LUT this must be a list of the same length as lut_nc_path
        (one BCW per part); each BCW must have exactly as many entries as its
        part has scenarios, and all parts must share the same grid.
    include_wind : bool
        If True, append per-scenario wind speed (extracted from netCDF
        windu/windv, per part) as a 4th feature column. Required for 4D LUT lookup.

    Returns
    -------
    dict
        LUT context with keys: features, maps_dict, lats, lons, grid_dims, ds,
        datasets, n_dims (3 or 4). 'ds' is the (first part's) dataset;
        'datasets' lists every opened part (close them all when done).
    """
    multipart = isinstance(lut_nc_path, (list, tuple))
    if not multipart:
        if isinstance(bcw_path, (list, tuple)):
            raise ValueError("bcw_path is a list but lut_nc_path is a single path.")
        return _load_lut_single(Path(lut_nc_path), Path(bcw_path) if bcw_path else None, include_wind)

    nc_paths = [Path(p) for p in lut_nc_path]
    if not nc_paths:
        raise ValueError("lut_nc_path is an empty list.")
    if not isinstance(bcw_path, (list, tuple)) or len(bcw_path) != len(nc_paths):
        raise ValueError(
            f"Multi-part LUT needs bcw_path as a list of the same length as lut_nc_path "
            f"({len(nc_paths)} parts)."
        )
    bcw_paths = [Path(p) for p in bcw_path]

    parts = []
    for ip, (nc_p, bcw_p) in enumerate(zip(nc_paths, bcw_paths), start=1):
        if not nc_p.exists():
            raise FileNotFoundError(f"LUT netCDF not found (part {ip}): {nc_p}")
        if not bcw_p.exists():
            raise FileNotFoundError(f"BCW not found (part {ip}): {bcw_p}")
        print(f"--- LUT part {ip}/{len(nc_paths)} ---")
        bcw_entries = parse_bcw(bcw_p)
        print(f"Parsed {len(bcw_entries)} LUT entries from BCW")
        print(f"Opening LUT netCDF: {nc_p}")
        ds = xr.open_dataset(nc_p, chunks={'time': LUT_CHUNK, 'nmax': -1, 'mmax': -1})
        scen_dim = detect_lut_in_netcdf(ds)[0]
        n_scen = ds.sizes[scen_dim]
        if len(bcw_entries) != n_scen:
            raise ValueError(
                f"Part {ip}: BCW has {len(bcw_entries)} entries but netCDF has {n_scen} "
                f"scenarios ({bcw_p} vs {nc_p})."
            )
        parts.append((ds, build_lut_from_dataset(ds, bcw_entries=bcw_entries, include_wind=include_wind)))

    # All parts must share grid, grid dims, period variable and role set
    _, first = parts[0]
    for ip, (_, other) in enumerate(parts[1:], start=2):
        for name, a_arr, b_arr in (('lats', first[2], other[2]), ('lons', first[3], other[3])):
            if np.shape(a_arr) != np.shape(b_arr) or not np.array_equal(a_arr, b_arr, equal_nan=True):
                raise ValueError(f"Part {ip}: {name} differ from part 1; parts must share the same grid.")
        if first[4] != other[4]:
            raise ValueError(f"Part {ip}: grid dims {other[4]} differ from part 1 {first[4]}.")
        if first[5] != other[5]:
            raise ValueError(f"Part {ip}: period variable '{other[5]}' differs from part 1 '{first[5]}'.")

    required = {'hs', 'tp', 'dir'}
    features = np.vstack([p[1][0] for p in parts])
    maps_dict = {}
    for role in required:
        arrs = [p[1][1][role] for p in parts]
        maps_dict[role] = xr.concat(arrs, dim=arrs[0].dims[0], coords='minimal',
                                    compat='override', join='override')
    datasets = [p[0] for p in parts]
    lats, lons, grid_dims, tp_var_name, tp_is_mean = first[2], first[3], first[4], first[5], first[6]

    print(f"\nLUT loaded ({len(parts)} parts): {features.shape[0]} scenarios, "
          f"variables: {list(maps_dict.keys())}")
    print(f"  Period variable: '{tp_var_name}' "
          f"({'MEAN period Tm01 - will be ~55-65% of spectral Tp' if tp_is_mean else 'spectral peak period Tp'})")

    return {
        'features': features,
        'maps_dict': maps_dict,
        'lats': lats,
        'lons': lons,
        'grid_dims': grid_dims,
        'ds': datasets[0],
        'datasets': datasets,
        'tp_var_name': tp_var_name,
        'tp_is_mean_period': tp_is_mean,
        'n_dims': features.shape[1],
    }


def _load_lut_single(lut_nc_path: Path, bcw_path, include_wind):
    """Single-file LUT load (original behaviour: count mismatch warns and truncates)."""
    if not lut_nc_path.exists():
        raise FileNotFoundError(f"LUT netCDF not found: {lut_nc_path}")

    bcw_entries = None
    if bcw_path and bcw_path.exists():
        bcw_entries = parse_bcw(bcw_path)
        print(f"Parsed {len(bcw_entries)} LUT entries from BCW")

    print(f"Opening LUT netCDF: {lut_nc_path}")
    ds = xr.open_dataset(lut_nc_path, chunks={'time': LUT_CHUNK, 'nmax': -1, 'mmax': -1})
    print(f"  Variables: {list(ds.data_vars.keys())}")
    print(f"  Dimensions: {dict(ds.sizes)}")

    features, maps_dict, lats, lons, grid_dims, tp_var_name, tp_is_mean = \
        build_lut_from_dataset(ds, bcw_entries=bcw_entries, include_wind=include_wind)

    # Filter to required variables only
    required = {'hs', 'tp', 'dir'}
    maps_dict = {k: v for k, v in maps_dict.items() if k in required}

    print(f"\nLUT loaded: {features.shape[0]} scenarios, variables: {list(maps_dict.keys())}")
    print(f"  Period variable: '{tp_var_name}' "
          f"({'MEAN period Tm01 - will be ~55-65% of spectral Tp' if tp_is_mean else 'spectral peak period Tp'})")

    return {
        'features': features,
        'maps_dict': maps_dict,
        'lats': lats,
        'lons': lons,
        'grid_dims': grid_dims,
        'ds': ds,
        'datasets': [ds],
        'tp_var_name': tp_var_name,
        'tp_is_mean_period': tp_is_mean,
        'n_dims': features.shape[1],
    }


def lut_values_at_point(lut, lon, lat, role='hs'):
    """Per-scenario value of a LUT map at the nearest valid grid cell to (lon, lat).

    "Valid" = active cell (kcs == 1 when the dataset has kcs) with a finite,
    non-fill (> -900) and non-negative value in the first scenario's map. Only
    that single cell is read from the (lazy) maps.

    Args:
        lut: dict from load_lut()
        lon, lat: target point (same units as the LUT x/y coordinates)
        role: 'hs', 'tp' or 'dir'

    Returns: (n_scenarios,) float array
    """
    maps = lut['maps_dict'][role]
    lats = np.asarray(lut['lats'], dtype=float)
    lons = np.asarray(lut['lons'], dtype=float)
    ydim, xdim = lut['grid_dims']
    if lats.ndim == 1:
        lons, lats = np.meshgrid(lons, lats)

    ref = np.asarray(maps.isel({maps.dims[0]: 0}).values, dtype=float)   # one 2-D map
    valid = np.isfinite(ref) & (ref > -900.0) & (ref >= 0.0) & np.isfinite(lats) & np.isfinite(lons)
    ds0 = lut.get('ds')
    if ds0 is not None and 'kcs' in ds0:
        valid &= (np.asarray(ds0['kcs'].values) == 1)
    if not valid.any():
        raise RuntimeError(f"No valid grid cell in LUT role '{role}'.")

    dx = (lons - lon) * np.cos(np.deg2rad(lat))
    dist = np.where(valid, np.hypot(dx, lats - lat), np.inf)
    j, i = np.unravel_index(np.argmin(dist), dist.shape)
    print(f"  LUT '{role}' at point ({lat:.4f}N, {lon:.4f}E): nearest valid cell "
          f"({lats[j, i]:.4f}N, {lons[j, i]:.4f}E), {dist[j, i] * 111.0:.1f} km away")

    def _values():
        return np.asarray(maps.isel({ydim: int(j), xdim: int(i)}).values, dtype=float)

    # A multi-part LUT spans several files, so it has no single file to cache against
    single = len(lut.get('datasets', [])) == 1
    return _lut_cached(ds0, f"{maps.name}_n{maps.shape[0]}_j{j}_i{i}", _values) if single else _values()


def extract_ww3_offshore_forcing(spatial_data, offshore_lon, offshore_lat,
                                 coarsening_factor=1, include_wind=False,
                                 fallback_wind=7.0,
                                 fnmoc_correction_config=None,
                                 wave_source=None,
                                 period_definition=None):
    """Extract WW3 wave conditions (and optionally wind) at an offshore point.

    Parameters
    ----------
    spatial_data : xr.Dataset
        WW3 spatial forecast (from WW3Fetcher.fetch_forecast_spatial)
    offshore_lon, offshore_lat : float
        Offshore point coordinates (should be in deep water)
    coarsening_factor : int
        Use every Nth timestep (default 1 = all timesteps)
    include_wind : bool
        If True, also extract 10-m wind speed; required for 4D LUT lookup.
    fallback_wind : float
        Constant wind speed [m/s] applied if include_wind=True but no wind
        variables are available in the WW3 dataset (default 7.0, typical
        tropical Pacific trade-wind value).
    fnmoc_correction_config : str or Path, optional
        Apply the Wave Glider-calibrated FNMOC-only correction (v2) before the
        LUT lookup. Requires source metadata identifying FNMOC Global025a and
        true spectral peak period. PacIOOS, ERA5 and T01 inputs are rejected
        rather than silently corrected with incompatible coefficients. v2
        corrects Hs by a constant offset and rotates the peak direction; the
        peak period is deliberately passed through unchanged.
    wave_source : str, optional
        Explicit wave-product provenance. If omitted, uses
        ``spatial_data.attrs['source']``.
    period_definition : str, optional
        Explicit definition of the ``tp`` field. If omitted, uses the ``tp``
        variable's ``definition``/``long_name`` or the dataset
        ``tp_definition`` attribute.

    Returns
    -------
    times : np.ndarray
        datetime64 array
    forcing : dict
        {'hs', 'tp', 'dir'} always; plus 'wnd' if include_wind=True
    """
    lon_idx = np.argmin(np.abs(spatial_data['lon'].values - offshore_lon))
    lat_idx = np.argmin(np.abs(spatial_data['lat'].values - offshore_lat))

    actual_lon = float(spatial_data['lon'].values[lon_idx])
    actual_lat = float(spatial_data['lat'].values[lat_idx])
    print(f"  Extracting WW3 at nearest grid point: ({actual_lat:.4f}\u00b0N, {actual_lon:.4f}\u00b0E)")

    all_times = len(spatial_data['time'])
    time_indices = list(range(0, all_times, coarsening_factor))

    times = spatial_data['time'].values[time_indices]
    hs = spatial_data['hs'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
    tp = spatial_data['tp'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()

    # Try 'dp' first (peak direction), fall back to 'dir'
    if 'dp' in spatial_data:
        dp = spatial_data['dp'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
    elif 'dir' in spatial_data:
        dp = spatial_data['dir'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
    else:
        raise KeyError("No direction variable ('dp' or 'dir') found in WW3 spatial data")

    # Report NaN counts
    n_nan_hs = np.isnan(hs).sum()
    n_nan_tp = np.isnan(tp).sum()
    n_nan_dp = np.isnan(dp).sum()
    n_any_nan = np.any(np.column_stack([np.isnan(hs), np.isnan(tp), np.isnan(dp)]), axis=1).sum()

    print(f"  Got {len(times)} timesteps: Hs=[{np.nanmin(hs):.2f}-{np.nanmax(hs):.2f}]m, "
          f"Tp=[{np.nanmin(tp):.1f}-{np.nanmax(tp):.1f}]s, Dir=[{np.nanmin(dp):.0f}-{np.nanmax(dp):.0f}]\u00b0")
    if n_any_nan > 0:
        print(f"  WARNING: {n_any_nan} timesteps have NaN values (Hs:{n_nan_hs}, Tp:{n_nan_tp}, Dir:{n_nan_dp})")

    forcing = {'hs': hs, 'tp': tp, 'dir': dp}

    if fnmoc_correction_config is not None:
        from fnmoc_wave_correction import correct_fnmoc_forcing

        source_label = wave_source or spatial_data.attrs.get('source', '')
        tp_attrs = spatial_data['tp'].attrs if 'tp' in spatial_data else {}
        period_label = (
            period_definition
            or tp_attrs.get('definition')
            or tp_attrs.get('long_name')
            or spatial_data.attrs.get('tp_definition', '')
        )
        forcing = correct_fnmoc_forcing(
            forcing,
            source_name=source_label,
            period_definition=period_label,
            config_path=fnmoc_correction_config,
        )
        n_valid = int(np.count_nonzero(forcing['fnmoc_correction_valid']))
        n_out = int(np.count_nonzero(forcing['fnmoc_correction_outside_support']))
        print(
            f"  Applied FNMOC v2 correction to {n_valid}/{len(times)} timesteps "
            f"({n_out} outside the calibration envelope)"
        )
        print(
            f"    Hs mean: {np.nanmean(forcing['hs_raw']):.2f} -> "
            f"{np.nanmean(forcing['hs']):.2f} m (constant offset)"
        )
        print(
            f"    Tp mean: {np.nanmean(forcing['tp']):.2f} s "
            f"(unchanged by design in v2)"
        )


    if include_wind:
        wnd = None
        # Try u10/v10 then a direct wind-speed variable
        u_names = ['u10', 'uwnd', 'ugrdsfc', 'u_10m', 'u10m']
        v_names = ['v10', 'vwnd', 'vgrdsfc', 'v_10m', 'v10m']
        speed_names = ['wspd', 'windspd', 'wind_speed', 'wsp']
        u_var = next((n for n in u_names if n in spatial_data), None)
        v_var = next((n for n in v_names if n in spatial_data), None)
        s_var = next((n for n in speed_names if n in spatial_data), None)
        if u_var and v_var:
            u = spatial_data[u_var].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
            v = spatial_data[v_var].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
            wnd = np.sqrt(u**2 + v**2)
            print(f"  Wind from '{u_var}'/'{v_var}': "
                  f"[{np.nanmin(wnd):.1f}-{np.nanmax(wnd):.1f}] m/s, mean={np.nanmean(wnd):.1f}")
        elif s_var:
            wnd = spatial_data[s_var].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten().astype(float)
            print(f"  Wind from '{s_var}': "
                  f"[{np.nanmin(wnd):.1f}-{np.nanmax(wnd):.1f}] m/s, mean={np.nanmean(wnd):.1f}")
        else:
            wnd = np.full(len(times), float(fallback_wind))
            print(f"  WARNING: no wind in WW3 dataset; using fallback constant {fallback_wind:.1f} m/s")
        forcing['wnd'] = wnd

    return times, forcing


def scale_hs_to_forcing(hs_maps, hs_lut_at_cell, hs_forcing, smin=0.3, smax=2.0):
    """Scale each timestep's Hs map so the LUT matches the forcing Hs at the offshore cell.

    rekey_query_hs cannot close where the LUT runs out of scenarios (e.g. Tp 6-8 s
    stops at Hs 2 m) or below its lowest Hs. The remaining ratio forcing/LUT at the
    offshore cell is applied to the whole Hs map, limited to smin..smax. It is 1
    where the re-key closed. Negative fill values and NaN are left alone.

    Returns: (scaled maps, (m,) scale factors)
    """
    hs_maps = np.array(hs_maps, dtype=float)
    lut_hs = np.asarray(hs_lut_at_cell, dtype=float)
    target = np.asarray(hs_forcing, dtype=float)
    s = np.ones(len(target))
    ok = np.isfinite(target) & np.isfinite(lut_hs) & (lut_hs > 0)
    s[ok] = np.clip(target[ok] / lut_hs[ok], smin, smax)
    factor = np.broadcast_to(s.reshape((-1,) + (1,) * (hs_maps.ndim - 1)), hs_maps.shape)
    return np.where(hs_maps >= 0, hs_maps * factor, hs_maps), s


def run_lut_downscaling(lut_context, times, forcing, method='linear', k=4, output_dir=None,
                        hs_at_query_cell=None):
    """Run LUT interpolation to produce spatial wave maps.

    Parameters
    ----------
    lut_context : dict
        From load_lut()
    times : np.ndarray
        datetime64 array of timesteps
    forcing : dict
        {'hs': ndarray, 'tp': ndarray, 'dir': ndarray}
    method : str
        'linear' (grid-based multilinear), 'kdtree' (K-nearest neighbors),
        or 'nearest' (single nearest neighbor)
    k : int
        Number of neighbors for kdtree method (default 4)
    output_dir : Path, optional
        Where to write the missing-conditions report
    hs_at_query_cell : ndarray (n_scenarios,), optional
        The LUT's own Hs at the offshore query cell (lut_values_at_point). If
        given, the query Hs is re-keyed with rekey_query_hs before interpolation and the
        Hs maps are scaled where that could not close (scale_hs_to_forcing).

    Returns
    -------
    dict
        maps_dict, times, lats, lons, grid_dims
    """
    features = lut_context['features']
    maps_dict = lut_context['maps_dict']
    n_dims = features.shape[1]

    # Build query features matching LUT dimensionality
    if n_dims == 4:
        if 'wnd' not in forcing:
            raise ValueError(
                "LUT is 4D (Hs, Tp, Dir, Wnd) but forcing dict has no 'wnd' key. "
                "Call extract_ww3_offshore_forcing(..., include_wind=True)."
            )
        query = np.column_stack([forcing['hs'], forcing['tp'], forcing['dir'], forcing['wnd']])
        print(f"  Query: {len(times)} timesteps, 4D features (Hs, Tp, Dir, Wnd)")
    else:
        query = np.column_stack([forcing['hs'], forcing['tp'], forcing['dir']])
        print(f"  Query: {len(times)} timesteps, 3D features (Hs, Tp, Dir)")

    if hs_at_query_cell is not None:
        query, rk = rekey_query_hs(features, hs_at_query_cell, query)
        print(f"  Hs re-key: {rk['n_rekeyed']}/{rk['n_rows']} rows re-keyed, "
              f"mean new/old Hs = {rk['mean_ratio']:.3f}")

    # Report NaN in query features
    n_nan_rows = np.any(np.isnan(query), axis=1).sum()
    if n_nan_rows > 0:
        print(f"  WARNING: {n_nan_rows}/{len(times)} query timesteps contain NaN  - output will be NaN for those")

    if method == 'linear':
        print(f"\nInterpolating maps using grid-based linear interpolation...")
        maps_out = interpolate_maps_linear(features, maps_dict, query, output_dir=output_dir)
    elif method == 'kdtree':
        print(f"\nInterpolating maps using KDTree (k={k} nearest neighbors)...")
        maps_out = interpolate_maps_kdtree(features, maps_dict, query, k=k)
    elif method == 'nearest':
        print(f"\nInterpolating maps using nearest-neighbor lookup...")
        maps_out = interpolate_maps_nearest(features, maps_dict, query)
    else:
        raise ValueError(f"Unknown interpolation method: '{method}'. Use 'linear', 'kdtree', or 'nearest'.")

    print(f"Interpolated {len(maps_out)} variables: {list(maps_out.keys())}")

    if hs_at_query_cell is not None:
        cell = {'hs': np.asarray(hs_at_query_cell, dtype=float)[:, None, None]}
        if method == 'linear':
            at_cell = interpolate_maps_linear(features, cell, query)['hs']
        elif method == 'kdtree':
            at_cell = interpolate_maps_kdtree(features, cell, query, k=k)['hs']
        else:
            at_cell = interpolate_maps_nearest(features, cell, query)['hs']
        maps_out['hs'], scale = scale_hs_to_forcing(maps_out['hs'], np.asarray(at_cell).reshape(-1), forcing['hs'])
        n_sc = int(np.sum(np.abs(scale - 1.0) > 0.05))
        print(f"  Hs scaling after re-key: {n_sc}/{len(scale)} timesteps changed by more than 5 %, "
              f"factor {scale.min():.2f}-{scale.max():.2f}")

    # Debug: compare WW3 forcing vs LUT output at domain centre
    lats_out = lut_context['lats']
    lons_out = lut_context['lons']
    if lats_out.ndim == 2:
        cy, cx = lats_out.shape[0] // 2, lats_out.shape[1] // 2
    else:
        cy, cx = len(lats_out) // 2, len(lons_out) // 2
    if 'hs' in maps_out and 'tp' in maps_out:
        hs_centre = maps_out['hs'][:, cy, cx]
        tp_centre = maps_out['tp'][:, cy, cx]
        valid = np.isfinite(hs_centre) & np.isfinite(tp_centre)
        if valid.any():
            print(f"\n  LUT output at domain centre (lat={float(lats_out[cy,cx] if lats_out.ndim==2 else lats_out[cy]):.3f}, "
                  f"lon={float(lons_out[cy,cx] if lons_out.ndim==2 else lons_out[cx]):.3f}):")
            print(f"    WW3 forcing:   Hs={np.nanmean(forcing['hs']):.2f}m, "
                  f"Tp={np.nanmean(forcing['tp']):.1f}s, Dir={np.nanmean(forcing['dir']):.0f} deg")
            print(f"    LUT output:    Hs={np.nanmean(hs_centre[valid]):.2f}m, "
                  f"Tp={np.nanmean(tp_centre[valid]):.1f}s")
            if 'dir' in maps_out:
                dir_centre = maps_out['dir'][:, cy, cx]
                dir_valid = dir_centre[valid]
                # Convert from SWAN Cartesian to Nautical FROM for display
                dir_naut = (270.0 - dir_valid) % 360.0
                print(f"    LUT dir (Naut): mean={np.nanmean(dir_naut):.0f} deg")
            tp_diff = abs(np.nanmean(tp_centre[valid]) - np.nanmean(forcing['tp']))
            if tp_diff > 2.0 and lut_context.get('tp_is_mean_period', False):
                print(f"    NOTE: Large Tp difference ({tp_diff:.1f}s) - LUT uses mean period "
                      f"variable '{lut_context.get('tp_var_name','?')}' (Tm01 ~ 55-65% of spectral Tp). "
                      f"Add 'rtp' or 'tps' output to your SWAN run for spectral peak period.")
            elif tp_diff > 2.0:
                print(f"    NOTE: Large Tp difference ({tp_diff:.1f}s) between WW3 forcing and LUT output "
                      f"at domain centre - this may be a sheltered/land cell. Check transect values for "
                      f"open-water locations.")

    return {
        'maps_dict': maps_out,
        'times': times,
        'lats': lut_context['lats'],
        'lons': lut_context['lons'],
        'grid_dims': lut_context['grid_dims'],
        'ds': lut_context['ds']
    }


def _mean_depth_map(depth, block=LUT_CHUNK):
    """2-D depth: the scenario mean of a 3-D (scenario, y, x) variable, read block by block."""
    if depth.ndim != 3:
        return depth.values
    dim = depth.dims[0]
    total, count = np.zeros(depth.shape[1:]), np.zeros(depth.shape[1:], dtype=int)
    for i in range(0, depth.sizes[dim], block):
        d = depth.isel({dim: slice(i, i + block)}).values
        ok = np.isfinite(d)
        total += np.where(ok, d, 0.0).sum(axis=0, dtype=float)
        count += ok.sum(axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def extract_lut_at_transects(lut_result, transects, convert_dir_to_nautical=True, min_depth=None):
    """Extract LUT wave results at transect locations.

    Produces the same output format as extract_snapwave_at_transects() so the
    downstream BEWARE2 pipeline works identically with either method.

    Parameters
    ----------
    lut_result : dict
        From run_lut_downscaling()
    transects : list
        List of Transect objects (with .id, .latitude, .longitude)
    convert_dir_to_nautical : bool
        Convert LUT direction from SWAN Cartesian to Nautical FROM (default True)
    min_depth : float, optional
        Minimum water depth [m] for extraction point (default: None, no filtering).
        If provided, the function will find the nearest point with depth >= min_depth.
        Requires depth data in the LUT dataset.

    Returns
    -------
    dict
        transect_wave_data[id] = {'time': ..., 'hs': ..., 'tp': ..., 'lon': ..., 'lat': ...}
    """
    maps_dict = lut_result['maps_dict']
    times = lut_result['times']
    lats = lut_result['lats']
    lons = lut_result['lons']
    ds = lut_result.get('ds', None)

    is_curvilinear = lats.ndim == 2
    
    # Try to get depth values if min_depth filtering is requested
    depth_values = None
    use_depth_filter = False
    if min_depth is not None and ds is not None:
        # Try common depth variable names
        for var in ['depth', 'waterdepth', 'Depth', 'DEPTH', 'dps', 'DPS', 'bathymetry']:
            if var in ds.data_vars or var in ds.coords:
                if ds[var].ndim == 3:
                    print(f"  Depth array is 3D (shape {ds[var].shape}), using mean over first dimension")
                depth_values = _lut_cached(ds, f'mean_{var}', lambda: _mean_depth_map(ds[var]))
                # Ensure positive depth (some datasets use negative for depth below surface)
                if np.nanmean(depth_values) < 0:
                    depth_values = -depth_values
                print(f"  Using depth filtering: min_depth = {min_depth:.1f} m (variable: {var}, shape: {depth_values.shape})")
                use_depth_filter = True
                break
        if depth_values is None:
            print(f"  WARNING: min_depth={min_depth:.1f}m requested but no depth variable found in LUT dataset. Depth filtering disabled.")
    elif min_depth is not None and ds is None:
        print(f"  WARNING: min_depth={min_depth:.1f}m requested but no dataset available. Depth filtering disabled.")
    
    # For curvilinear grids, build a mask of valid (non-NaN) grid points
    if is_curvilinear:
        # Valid points have valid coordinates and valid Hs data (at least one timestep)
        valid_coords = np.isfinite(lats) & np.isfinite(lons)
        # Check if Hs data is valid (not all NaN across time)
        hs_valid = np.any(np.isfinite(maps_dict['hs']), axis=0)
        valid_mask = valid_coords & hs_valid
        
        # Apply depth filtering if requested
        if use_depth_filter and depth_values is not None:
            depth_mask = depth_values >= min_depth
            valid_mask = valid_mask & depth_mask
            n_deep = np.sum(depth_mask)
            print(f"  Found {n_deep} nodes with depth >= {min_depth:.1f} m")
        
        n_valid = np.sum(valid_mask)
        print(f"  LUT grid: {n_valid} valid points out of {lats.size} total")

    transect_wave_data = {}
    for transect in transects:
        if is_curvilinear:
            # Compute distance only for valid grid points
            dist = np.full_like(lats, np.inf)
            dist[valid_mask] = ((lats[valid_mask] - transect.latitude)**2 + 
                               (lons[valid_mask] - transect.longitude)**2)
            
            if np.all(np.isinf(dist)):
                print(f"  WARNING: {transect.id} - No valid LUT grid points found!")
                # Return NaN arrays
                transect_wave_data[transect.id] = {
                    'time': times,
                    'hs': np.full(len(times), np.nan),
                    'tp': np.full(len(times), np.nan),
                    'dir': np.full(len(times), np.nan),
                    'lon': transect.longitude,
                    'lat': transect.latitude,
                }
                continue
                
            min_idx = np.unravel_index(np.argmin(dist), dist.shape)
            lat_idx, lon_idx = min_idx
            actual_lat = float(lats[lat_idx, lon_idx])
            actual_lon = float(lons[lat_idx, lon_idx])
        else:
            # Regular grid - find nearest point with depth filtering
            if use_depth_filter and depth_values is not None:
                # Create mask of valid depths
                depth_mask = depth_values >= min_depth
                
                # Find indices of points meeting depth criterion
                if depth_values.ndim == 2:
                    # 2D depth array (lat x lon)
                    valid_indices = np.argwhere(depth_mask)
                    if len(valid_indices) == 0:
                        print(f"  WARNING: {transect.id} - No points with depth >= {min_depth:.1f} m!")
                        transect_wave_data[transect.id] = {
                            'time': times,
                            'hs': np.full(len(times), np.nan),
                            'tp': np.full(len(times), np.nan),
                            'dir': np.full(len(times), np.nan),
                            'lon': transect.longitude,
                            'lat': transect.latitude,
                        }
                        continue
                    
                    # Find nearest valid point
                    dist = ((lats[valid_indices[:, 0]] - transect.latitude)**2 + 
                           (lons[valid_indices[:, 1]] - transect.longitude)**2)
                    nearest_idx = np.argmin(dist)
                    lat_idx = valid_indices[nearest_idx, 0]
                    lon_idx = valid_indices[nearest_idx, 1]
                else:
                    # 1D coordinate arrays - need to build 2D depth mask
                    lat_idx = np.argmin(np.abs(lats - transect.latitude))
                    lon_idx = np.argmin(np.abs(lons - transect.longitude))
            else:
                lat_idx = np.argmin(np.abs(lats - transect.latitude))
                lon_idx = np.argmin(np.abs(lons - transect.longitude))
            
            actual_lat = float(lats[lat_idx])
            actual_lon = float(lons[lon_idx])

        hs_ts = maps_dict['hs'][:, lat_idx, lon_idx].copy()
        tp_ts = maps_dict['tp'][:, lat_idx, lon_idx].copy()

        # Extract direction and convert SWAN Cartesian -> Nautical FROM
        dir_ts = None
        if 'dir' in maps_dict:
            dir_cart = maps_dict['dir'][:, lat_idx, lon_idx].copy()
            if convert_dir_to_nautical:
                dir_ts = (270.0 - dir_cart) % 360.0
            else:
                dir_ts = dir_cart

        # Check if extracted data is all NaN
        if np.all(np.isnan(hs_ts)):
            print(f"  WARNING: {transect.id} - Extracted Hs is all NaN at grid point ({actual_lat:.4f}, {actual_lon:.4f})")

        # Warn if extraction point is far from transect
        dist_deg = np.sqrt((actual_lat - transect.latitude)**2 + (actual_lon - transect.longitude)**2)
        if dist_deg > 0.1:
            print(f"  WARNING: {transect.id} - LUT grid point ({actual_lat:.4f}, {actual_lon:.4f}) is "
                  f"{dist_deg:.3f} deg from transect ({transect.latitude:.4f}, {transect.longitude:.4f})")

        transect_wave_data[transect.id] = {
            'time': times,
            'hs': hs_ts,
            'tp': tp_ts,
            'dir': dir_ts,
            'lon': transect.longitude,
            'lat': transect.latitude,
        }

    print(f"  Extracted LUT results at {len(transect_wave_data)} transects")
    return transect_wave_data


def create_lut_spatial_plots(
    lut_result,
    spatial_data,
    transects,
    output_dir,
    method_label='LUT',
    n_snapshots=6,
    subfolder="03_downscaled_forecast",
    hs_vmin=0.0,
    hs_vmax=3.0,
    tp_vmin=0.0,
    tp_vmax=15.0,
    zoom_box=None,
):
    """Create WW3 vs LUT comparison plots for wave height, period and direction.

    Generates three sets of side-by-side plots (left=WW3 offshore, right=LUT nearshore):
      - wave_height_TIMESTAMP.png    : Hs [m]
      - wave_period_TIMESTAMP.png    : Tp / mean period [s]
      - wave_direction_TIMESTAMP.png : Wave direction [deg, Nautical FROM]
    """
    import matplotlib.pyplot as plt

    maps_dict = lut_result['maps_dict']
    times = lut_result['times']
    lats = lut_result['lats']
    lons = lut_result['lons']

    is_curvilinear = lats.ndim == 2
    n_times = len(times)
    time_indices = np.linspace(0, n_times - 1, min(n_snapshots, n_times), dtype=int)

    spatial_dir = Path(output_dir) / subfolder
    spatial_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n  Creating WW3 vs {method_label} comparison plots ({len(time_indices)} snapshots)...")
    print(f"  Wave height scale: [{hs_vmin:.2f}, {hs_vmax:.2f}] m")
    print(f"  Wave period scale: [{tp_vmin:.1f}, {tp_vmax:.1f}] s")

    if is_curvilinear:
        vc = np.isfinite(lats) & np.isfinite(lons)
        lon_min_g = float(np.nanmin(lons[vc])); lon_max_g = float(np.nanmax(lons[vc]))
        lat_min_g = float(np.nanmin(lats[vc])); lat_max_g = float(np.nanmax(lats[vc]))
    else:
        lon_min_g = float(lons.min()); lon_max_g = float(lons.max())
        lat_min_g = float(lats.min()); lat_max_g = float(lats.max())

    buf = 0.02
    extent = [lon_min_g - buf, lon_max_g + buf, lat_min_g - buf, lat_max_g + buf]
    transect_lons = [t.longitude for t in transects]
    transect_lats = [t.latitude for t in transects]
    def _ww3_mesh(ax, data2d, cmap, vmin, vmax):
        lon_w = spatial_data['lon'].values
        lat_w = spatial_data['lat'].values
        lg, ll = np.meshgrid(lon_w, lat_w)
        return ax.pcolormesh(lg, ll, data2d, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax)

    def _lut_mesh(ax, data2d, cmap, vmin, vmax):
        if is_curvilinear:
            return ax.pcolormesh(lons, lats, data2d, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax)
        lg, ll = np.meshgrid(lons, lats)
        return ax.pcolormesh(lg, ll, data2d, shading='auto', cmap=cmap, vmin=vmin, vmax=vmax)

    def _add_transects(ax, marker_color='white'):
        ax.plot(transect_lons, transect_lats, 'r^', markersize=8,
                markeredgecolor=marker_color, markeredgewidth=1.5, label='Transects', zorder=5)
        for t in transects:
            if extent[0] <= t.longitude <= extent[1] and extent[2] <= t.latitude <= extent[3]:
                ax.annotate(t.id, (t.longitude, t.latitude), xytext=(5, 5),
                            textcoords='offset points', fontsize=8, color='white', fontweight='bold',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.7))

    def _style(ax, title):
        ax.set_xlabel('Longitude [deg E]', fontsize=11)
        ax.set_ylabel('Latitude [deg N]', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right', fontsize=9)

    def _dir_arrow(ax, dir_deg):
        ax_x, ax_y = 0.08, 0.92
        math_ang = np.radians(90.0 - (float(dir_deg) + 180.0))
        le = 0.08
        ax.annotate('', xy=(ax_x + le*np.cos(math_ang), ax_y + le*np.sin(math_ang)),
                    xytext=(ax_x, ax_y), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', lw=3, color='white'))
        ax.text(ax_x, ax_y - 0.05, f'{float(dir_deg):.0f} deg',
                transform=ax.transAxes, fontsize=10, fontweight='bold',
                ha='center', va='top', color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))

    def _centre_val(arr2d):
        if is_curvilinear:
            cy, cx = lats.shape[0]//2, lats.shape[1]//2
        else:
            cy, cx = len(lats)//2, len(lons)//2
        v = float(arr2d[cy, cx])
        return v if np.isfinite(v) else float(np.nanmean(arr2d))

    def _save_fig(fig, name, time_fn):
        import warnings as _w
        with _w.catch_warnings():
            _w.filterwarnings('ignore', message='.*tight_layout.*', category=UserWarning)
            plt.tight_layout(rect=[0, 0, 0.90, 0.96])
        p = spatial_dir / f"{name}_{time_fn}.png"
        plt.savefig(p, dpi=150, bbox_inches='tight')
        plt.close()
        return p

    ww3_times = spatial_data['time'].values
    fig_paths = []

    for idx, time_idx in enumerate(time_indices):
        time_val = times[time_idx]
        time_str = str(time_val)[:19].replace('T', ' ')
        time_fn = str(time_val)[:16].replace('T', '_').replace(':', '')
        wt = int(np.argmin(np.abs(ww3_times - time_val)))

        hs_map = maps_dict['hs'][time_idx]
        if np.all(np.isnan(hs_map)):
            print(f"    Skipping {time_str} (all NaN)")
            continue

        hs_ww3 = spatial_data['hs'].isel(time=wt).squeeze().values
        tp_ww3 = (spatial_data['tp'].isel(time=wt).squeeze().values
                  if 'tp' in spatial_data else None)
        dir_var = ('dp' if 'dp' in spatial_data.variables
                   else ('dir' if 'dir' in spatial_data.variables else None))
        dp_ww3 = spatial_data[dir_var].isel(time=wt).squeeze().values if dir_var else None
        mean_dir = float(np.nanmean(dp_ww3)) if dp_ww3 is not None else None

        # wave_height
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        im1 = _ww3_mesh(ax1, hs_ww3, 'viridis', hs_vmin, hs_vmax)
        ax1.plot(transect_lons, transect_lats, 'r^', markersize=8,
                 markeredgecolor='white', markeredgewidth=1.5, label='Transects', zorder=5)
        if mean_dir is not None:
            _dir_arrow(ax1, mean_dir)
        _style(ax1, 'A) WW3 Offshore - Wave Height')
        im2 = _lut_mesh(ax2, hs_map, 'viridis', hs_vmin, hs_vmax)
        _add_transects(ax2)
        _style(ax2, f'B) {method_label} Nearshore - Wave Height')
        cba = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cb_hs = fig.colorbar(im2, cax=cba)
        cb_hs.set_label('Hs [m]', fontsize=11, fontweight='bold')
        cb_hs.set_ticks(np.arange(hs_vmin, hs_vmax + 0.25, 0.25))
        fig.suptitle(f'Wave Height: WW3 vs {method_label} - {time_str}',
                     fontsize=14, fontweight='bold', y=0.98)
        fig_paths.append(_save_fig(fig, 'overview', time_fn))

        # zoomed wave_height (if zoom_box provided)
        if zoom_box is not None:
            zoom_lon_min, zoom_lon_max, zoom_lat_min, zoom_lat_max = zoom_box
            fig_z, (ax1z, ax2z) = plt.subplots(1, 2, figsize=(18, 8))
            _ww3_mesh(ax1z, hs_ww3, 'viridis', hs_vmin, hs_vmax)
            ax1z.plot(transect_lons, transect_lats, 'r^', markersize=10,
                      markeredgecolor='white', markeredgewidth=1.5, label='Transects', zorder=5)
            for t in transects:
                if zoom_lon_min <= t.longitude <= zoom_lon_max and zoom_lat_min <= t.latitude <= zoom_lat_max:
                    ax1z.annotate(t.id, (t.longitude, t.latitude), xytext=(5, 5),
                                  textcoords='offset points', fontsize=8, color='white', fontweight='bold',
                                  bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.7))
            if mean_dir is not None:
                _dir_arrow(ax1z, mean_dir)
            ax1z.set_xlabel('Longitude [deg E]', fontsize=11)
            ax1z.set_ylabel('Latitude [deg N]', fontsize=11)
            ax1z.set_title('A) WW3 Offshore - Wave Height (Zoomed)', fontsize=12, fontweight='bold')
            ax1z.set_xlim(zoom_lon_min, zoom_lon_max)
            ax1z.set_ylim(zoom_lat_min, zoom_lat_max)
            ax1z.grid(True, alpha=0.3, linestyle='--')
            ax1z.legend(loc='upper right', fontsize=9)

            im2z = _lut_mesh(ax2z, hs_map, 'viridis', hs_vmin, hs_vmax)
            _add_transects(ax2z)
            for t in transects:
                if zoom_lon_min <= t.longitude <= zoom_lon_max and zoom_lat_min <= t.latitude <= zoom_lat_max:
                    ax2z.annotate(t.id, (t.longitude, t.latitude), xytext=(5, 5),
                                  textcoords='offset points', fontsize=8, color='white', fontweight='bold',
                                  bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.7))
            ax2z.set_xlabel('Longitude [deg E]', fontsize=11)
            ax2z.set_ylabel('Latitude [deg N]', fontsize=11)
            ax2z.set_title(f'B) {method_label} Nearshore - Wave Height (Zoomed)', fontsize=12, fontweight='bold')
            ax2z.set_xlim(zoom_lon_min, zoom_lon_max)
            ax2z.set_ylim(zoom_lat_min, zoom_lat_max)
            ax2z.grid(True, alpha=0.3, linestyle='--')
            ax2z.legend(loc='upper right', fontsize=9)

            cba_z = fig_z.add_axes([0.92, 0.15, 0.02, 0.7])
            cb_z = fig_z.colorbar(im2z, cax=cba_z)
            cb_z.set_label('Hs [m]', fontsize=11, fontweight='bold')
            cb_z.set_ticks(np.arange(hs_vmin, hs_vmax + 0.25, 0.25))
            fig_z.suptitle(f'Wave Height (Zoomed): WW3 vs {method_label} - {time_str}',
                           fontsize=14, fontweight='bold', y=0.98)
            fig_paths.append(_save_fig(fig_z, 'zoomed', time_fn))

        # wave_period
        tp_map = maps_dict.get('tp')
        if tp_map is not None:
            tp_slice = tp_map[time_idx]
            tp_c = _centre_val(tp_slice)
            ww3_tp_mean = float(np.nanmean(tp_ww3)) if tp_ww3 is not None else np.nan
            note = ''
            if np.isfinite(ww3_tp_mean) and abs(tp_c - ww3_tp_mean) > 2.0:
                note = (f'\nNOTE: LUT period ({tp_c:.1f}s) vs WW3 Tp ({ww3_tp_mean:.1f}s)'
                        f' - LUT may store mean period (Tm01 ~ 55-65% of Tp)')
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
            tp_data_ww3 = tp_ww3 if tp_ww3 is not None else np.full_like(hs_ww3, np.nan)
            im1 = _ww3_mesh(ax1, tp_data_ww3, 'plasma', tp_vmin, tp_vmax)
            ax1.plot(transect_lons, transect_lats, 'r^', markersize=8,
                     markeredgecolor='white', markeredgewidth=1.5, label='Transects', zorder=5)
            if mean_dir is not None:
                _dir_arrow(ax1, mean_dir)
            _style(ax1, 'A) WW3 Offshore - Peak Period (Tp)')
            im2 = _lut_mesh(ax2, tp_slice, 'plasma', tp_vmin, tp_vmax)
            _add_transects(ax2)
            ax2.text(0.02, 0.05, f'Domain centre: {tp_c:.1f} s', transform=ax2.transAxes,
                     fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
            _style(ax2, f'B) {method_label} Nearshore - Wave Period [s]')
            cba = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            fig.colorbar(im2, cax=cba).set_label('Tp [s]', fontsize=11, fontweight='bold')
            fig.suptitle(f'Wave Period: WW3 vs {method_label} - {time_str}{note}',
                         fontsize=13, fontweight='bold', y=0.98)
            fig_paths.append(_save_fig(fig, 'wave_period', time_fn))

        # wave_direction
        dir_map = maps_dict.get('dir')
        if dir_map is not None:
            dir_naut = (270.0 - dir_map[time_idx]) % 360.0
            dir_c = _centre_val(dir_naut)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
            dp_data = dp_ww3 if dp_ww3 is not None else np.full_like(hs_ww3, np.nan)
            im1 = _ww3_mesh(ax1, dp_data, 'hsv', 0, 360)
            ax1.plot(transect_lons, transect_lats, 'r^', markersize=8,
                     markeredgecolor='black', markeredgewidth=1.5, label='Transects', zorder=5)
            if mean_dir is not None:
                _dir_arrow(ax1, mean_dir)
            _style(ax1, 'A) WW3 Offshore - Wave Direction (Nautical FROM)')
            im2 = _lut_mesh(ax2, dir_naut, 'hsv', 0, 360)
            _add_transects(ax2, marker_color='black')
            ax2.text(0.02, 0.05, f'Domain centre: {dir_c:.0f} deg', transform=ax2.transAxes,
                     fontsize=10, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
            _style(ax2, f'B) {method_label} Nearshore - Wave Direction (Nautical FROM)')
            cba = fig.add_axes([0.92, 0.15, 0.02, 0.7])
            cb = fig.colorbar(im2, cax=cba)
            cb.set_label('Direction [deg, Nautical FROM]', fontsize=11, fontweight='bold')
            cb.set_ticks([0, 45, 90, 135, 180, 225, 270, 315, 360])
            cb.set_ticklabels(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW', 'N'])
            fig.suptitle(f'Wave Direction: WW3 vs {method_label} - {time_str}',
                         fontsize=14, fontweight='bold', y=0.98)
            fig_paths.append(_save_fig(fig, 'wave_direction', time_fn))

        if (idx + 1) % 5 == 0 or idx + 1 == len(time_indices):
            print(f"    Completed {idx + 1}/{len(time_indices)} figures")

    n_ov  = sum(1 for p in fig_paths if 'overview'        in p.name)
    n_zm  = sum(1 for p in fig_paths if 'zoomed'          in p.name)
    n_tp  = sum(1 for p in fig_paths if 'wave_period'    in p.name)
    n_dir = sum(1 for p in fig_paths if 'wave_direction' in p.name)
    print(f"  All comparison plots saved to: {spatial_dir}")
    print(f"    overview: {n_ov}  zoomed: {n_zm}  wave_period: {n_tp}  wave_direction: {n_dir}")
    return fig_paths

