"""
Kwajalein Atoll Wave Runup Forecasting Application
==================================================

Wave runup forecasting system for Kwajalein Atoll using WW3 and BEWARE2.

Usage:
    python usage_roi.py
"""

# Standard packages
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt

# Import forecasting tools
sys.path.insert(0, str(Path(__file__).parent.parent))
from beware_ews import (
    WaveRunupForecaster,
    ProfileMatcher,
    filter_transects,
    create_transect_visualizations,
    create_twl_histogram,
    create_spatial_plots,
    create_comparison_plots,
    copy_profile_images,
    create_probability_summary,
    prepare_snapwave_inputs,
    run_snapwave,
    extract_snapwave_at_transects,
    predict_tide,
    get_kwajalein_constituents
)
from wave_lut import (
    load_lut,
    lut_values_at_point,
    extract_ww3_offshore_forcing,
    run_lut_downscaling,
    extract_lut_at_transects,
    save_output_netcdf,
    create_lut_spatial_plots
)

def get_output_directory(
    area_name: str = "kwajalein", 
    base_dir: str = r"m:\ews_roi_namur\04_flooding_BEWARE\04_model_runs\realtime",
    downscale_method: str = "snapwave",
    lut_method: str = "linear"
) -> Path:
    """Create timestamped output directory for forecasts.
    
    Parameters
    ----------
    area_name : str
        Name of the area (e.g., 'kwajalein', 'guam')
    base_dir : str
        Base directory for model runs
    downscale_method : str
        Downscaling method: 'snapwave' or 'lut'
    lut_method : str
        LUT interpolation method: 'linear' or 'kdtree' (only used when downscale_method='lut')
    """
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    
    date_str = datetime.now().strftime("%Y%m%d")
    
    # Build method suffix for directory name
    if downscale_method == 'snapwave':
        method_suffix = "snapwave"
    elif downscale_method == 'lut':
        method_suffix = f"LUT_{lut_method}"
    else:
        method_suffix = downscale_method
    
    # Find next simulation number for this area and method combination
    existing_sims = list(base_path.glob(f"{date_str}_{area_name}_{method_suffix}_simulation*"))
    sim_numbers = []
    for sim in existing_sims:
        try:
            num = int(sim.name.split('_simulation')[1])
            sim_numbers.append(num)
        except (IndexError, ValueError):
            pass
    
    next_num = max(sim_numbers) + 1 if sim_numbers else 1
    output_dir = base_path / f"{date_str}_{area_name}_{method_suffix}_simulation{next_num:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return output_dir


def plot_model_extent(
    snapwave_template_dir: Path,
    transects: list,
    output_dir: Path,
    title: str = "SnapWave Model Extent and Boundary Points",
    zoom_box: tuple = None
):
    """Create a plot showing the model extent, boundary points, and transect locations.
    
    Parameters
    ----------
    snapwave_template_dir : Path
        Path to the SnapWave template directory containing bndpoints.txt and boundary.enc
    transects : list
        List of Transect objects with longitude and latitude attributes
    output_dir : Path
        Directory to save the output plot
    title : str
        Plot title
    zoom_box : tuple, optional
        Zoom region as (lon_min, lon_max, lat_min, lat_max). If provided, creates
        a second zoomed-in plot of this region.
    
    Returns
    -------
    Path or None
        Path to the saved figure, or None if files not found
    """
    print("\n  Creating model extent plot...")
    
    bnd_points_file = snapwave_template_dir / "bndpoints.txt"
    boundary_enc_file = snapwave_template_dir / "boundary.enc"
    grid_file = snapwave_template_dir / "Kwajalein_net.nc"
    
    if not bnd_points_file.exists():
        print(f"  WARNING: Boundary points file not found: {bnd_points_file}")
        return None
    
    # Load boundary points (forcing locations)
    bnd_points = np.loadtxt(bnd_points_file)
    bnd_lons = bnd_points[:, 0]
    bnd_lats = bnd_points[:, 1]
    print(f"  Loaded {len(bnd_points)} boundary forcing points")
    
    # Load model extent polygon if available
    extent_lons, extent_lats = None, None
    if boundary_enc_file.exists():
        extent_data = np.loadtxt(boundary_enc_file)
        extent_lons = extent_data[:, 0]
        extent_lats = extent_data[:, 1]
        print(f"  Loaded model extent polygon ({len(extent_data)} vertices)")
    
    # Load grid mesh if available
    mesh_x, mesh_y = None, None
    if grid_file.exists():
        try:
            grid_ds = xr.open_dataset(grid_file)
            # Try different variable names for mesh coordinates
            for x_name in ['mesh2d_node_x', 'node_x', 'x']:
                if x_name in grid_ds:
                    mesh_x = grid_ds[x_name].values
                    break
            for y_name in ['mesh2d_node_y', 'node_y', 'y']:
                if y_name in grid_ds:
                    mesh_y = grid_ds[y_name].values
                    break
            if mesh_x is not None and mesh_y is not None:
                print(f"  Loaded grid mesh ({len(mesh_x)} nodes)")
            grid_ds.close()
        except Exception as e:
            print(f"  Could not load grid mesh: {e}")
    
    # Extract transect coordinates
    transect_lons = [t.longitude for t in transects]
    transect_lats = [t.latitude for t in transects]
    
    # Create the figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot grid mesh nodes (if available) - small grey dots
    if mesh_x is not None and mesh_y is not None:
        ax.scatter(mesh_x, mesh_y, s=0.5, c='lightgray', alpha=0.5, label='Grid nodes')
    
    # Plot model extent polygon (if available)
    if extent_lons is not None and extent_lats is not None:
        # Close the polygon by appending first point
        ext_lons_closed = np.append(extent_lons, extent_lons[0])
        ext_lats_closed = np.append(extent_lats, extent_lats[0])
        ax.plot(ext_lons_closed, ext_lats_closed, 'b-', linewidth=2, 
                label='Model extent', zorder=2)
        ax.fill(ext_lons_closed, ext_lats_closed, alpha=0.1, color='blue')
    
    # Plot boundary forcing points
    ax.scatter(bnd_lons, bnd_lats, s=60, c='orange', marker='s', 
               edgecolors='black', linewidths=0.5, label='Boundary forcing points', zorder=3)
    
    # Plot transect locations
    ax.scatter(transect_lons, transect_lats, s=100, c='red', marker='^',
               edgecolors='white', linewidths=1.5, label='Transect locations', zorder=4)
    
    # Add transect labels
    for t in transects:
        ax.annotate(t.id, (t.longitude, t.latitude), 
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, color='darkred', fontweight='bold')
    
    # Formatting
    ax.set_xlabel('Longitude [°E]', fontsize=12)
    ax.set_ylabel('Latitude [°N]', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=10)
    ax.set_aspect('equal', adjustable='box')
    
    # Add extent info text box
    info_text = f"Boundary points: {len(bnd_points)}\nTransects: {len(transects)}"
    if extent_lons is not None:
        info_text += f"\nExtent: [{extent_lons.min():.2f}°E, {extent_lons.max():.2f}°E]"
        info_text += f"\n        [{extent_lats.min():.2f}°N, {extent_lats.max():.2f}°N]"
    ax.text(0.02, 0.02, info_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
    
    plt.tight_layout()
    
    # Save figure
    fig_path = output_dir / "model_extent_boundary_points.png"
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved: {fig_path}")
    
    # Create zoomed-in plot if zoom_box is provided
    if zoom_box is not None:
        zoom_lon_min, zoom_lon_max, zoom_lat_min, zoom_lat_max = zoom_box
        
        fig_zoom, ax_zoom = plt.subplots(figsize=(12, 10))
        
        # Plot grid mesh nodes (if available) - small grey dots
        if mesh_x is not None and mesh_y is not None:
            ax_zoom.scatter(mesh_x, mesh_y, s=1, c='lightgray', alpha=0.5, label='Grid nodes')
        
        # Plot model extent polygon (if available)
        if extent_lons is not None and extent_lats is not None:
            ext_lons_closed = np.append(extent_lons, extent_lons[0])
            ext_lats_closed = np.append(extent_lats, extent_lats[0])
            ax_zoom.plot(ext_lons_closed, ext_lats_closed, 'b-', linewidth=2, 
                    label='Model extent', zorder=2)
            ax_zoom.fill(ext_lons_closed, ext_lats_closed, alpha=0.1, color='blue')
        
        # Plot boundary forcing points
        ax_zoom.scatter(bnd_lons, bnd_lats, s=80, c='orange', marker='s', 
                   edgecolors='black', linewidths=0.5, label='Boundary forcing points', zorder=3)
        
        # Plot transect locations
        ax_zoom.scatter(transect_lons, transect_lats, s=120, c='red', marker='^',
                   edgecolors='white', linewidths=1.5, label='Transect locations', zorder=4)
        
        # Add transect labels (larger font for zoom)
        for t in transects:
            ax_zoom.annotate(t.id, (t.longitude, t.latitude), 
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=9, color='darkred', fontweight='bold')
        
        # Set zoom limits
        ax_zoom.set_xlim(zoom_lon_min, zoom_lon_max)
        ax_zoom.set_ylim(zoom_lat_min, zoom_lat_max)
        
        # Formatting
        ax_zoom.set_xlabel('Longitude [°E]', fontsize=12)
        ax_zoom.set_ylabel('Latitude [°N]', fontsize=12)
        ax_zoom.set_title(f"{title} (Zoomed)", fontsize=14, fontweight='bold')
        ax_zoom.grid(True, alpha=0.3, linestyle='--')
        ax_zoom.legend(loc='upper right', fontsize=10)
        ax_zoom.set_aspect('equal', adjustable='box')
        
        # Add zoom extent info text box
        # Count items within zoom box
        bnd_in_zoom = np.sum((bnd_lons >= zoom_lon_min) & (bnd_lons <= zoom_lon_max) & 
                            (bnd_lats >= zoom_lat_min) & (bnd_lats <= zoom_lat_max))
        transects_in_zoom = sum(1 for t in transects if 
                               zoom_lon_min <= t.longitude <= zoom_lon_max and 
                               zoom_lat_min <= t.latitude <= zoom_lat_max)
        
        info_text_zoom = f"Boundary points in view: {bnd_in_zoom}\nTransects in view: {transects_in_zoom}"
        info_text_zoom += f"\nZoom: [{zoom_lon_min:.2f}°E, {zoom_lon_max:.2f}°E]"
        info_text_zoom += f"\n      [{zoom_lat_min:.2f}°N, {zoom_lat_max:.2f}°N]"
        ax_zoom.text(0.02, 0.02, info_text_zoom, transform=ax_zoom.transAxes, fontsize=9,
                verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        plt.tight_layout()
        
        # Save zoomed figure
        fig_path_zoom = output_dir / "model_extent_boundary_points_zoomed.png"
        plt.savefig(fig_path_zoom, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"  Saved: {fig_path_zoom}")
    
    return fig_path

def main():
    """Run Kwajalein Atoll wave runup forecast."""
    print("\n" + "="*70)
    print("KWAJALEIN ATOLL - WAVE RUNUP FORECASTING SYSTEM")
    print("="*70)
    
    # =================================================================
    # KWAJALEIN-SPECIFIC CONFIGURATION
    # =================================================================
    
    # Area name
    AREA_NAME               = "kwajalein"
    
    # Kwajalein file paths
    beware2_path            = r"m:\ews_roi_namur\01_data\BEWARE2data.nc"
    transects_shp           = r"m:\ews_roi_namur\01_data\20260316_transects\output\transect_starting_WGS84.shp"
    snapwave_template       = Path(r"m:\ews_roi_namur\03_waves_snapwave\03_model_setup\snapwave\01_kwajalein_opt")
    snapwave_exe            = r"d:\Git\SnapWave\SnapWave\x64\Release\snapwave.exe"

    # Continuous slope correction: interpolate stored factors within 0.05-0.20.
    BEWARE_BEACH_SLOPE = 0.10  # change to 0.07 for a uniform 7% beach slope

    # Profile matching (probability-weighted BEWARE2)
    PROB_MATCH_MAT          = r"m:\ews_roi_namur\01_data\20260316_transects\output\Results\Kwaj_v1_Prob_Match.mat"
    PROFILE_IMAGE_DIR       = Path(r"m:\ews_roi_namur\01_data\20260316_transects\output\pngs")
    USE_PROFILE_MATCHING    = True      # Use probability-weighted BEWARE2 (True) or single profile (False)

    # Transect filtering: 'all', 'every_nth', or 'by_id'
    TRANSECT_FILTER_MODE    = 'by_id'
    TRANSECT_FILTER_STEP    = 100       # Used when mode='every_nth' (e.g., 25, 100)
    # Used when mode='by_id'
    TRANSECT_FILTER_IDS     = ['T0001', 
                               'T0037', 'T0038', 'T0039', 'T0040', 'T0041', 'T0042', 'T0043', 'T0044', 'T0045', 'T0046', 'T0047', 'T0048', 'T0049', 'T0050', 'T0051', 'T0052', 'T0053', 'T0054', 'T0055', 'T0056', 'T0057', 'T0058', 'T0059', 'T0060', 'T0061', 'T0062', 'T0063', 'T0064', 'T0065', 'T0066', 'T0067', 'T0068', 'T0069', 'T0070', 'T0071', 'T0072', 'T0073', 'T0074', 'T0075', 'T0076', 'T0077', 'T0078',
                               'T0751', 'T0946', 'T0973', 'T0995', 'T1559', 'T1559', 'T2299', 'T2458', 'T2939']  
    COMPUTE_R2_PERCENTILES  = True     # R2 percentile estimates from BEWARE2

    # Downscaling method: 'snapwave' (dynamic model) or 'lut' (lookup table)
    DOWNSCALE_METHOD        = 'lut'

    # Forecast configuration
    FORECAST_HOURS          = 5*24      # 5 days
    HISTORICAL_DAYS         = 0.5       # 0.5 day history
    BEWARE2_PROFILE_IDX     = 0         # Fallback profile index if not using profile matching
    COARSENING_FACTOR       = 1         # hourly for SnapWave (from hourly WW3)
    USE_TIDAL_PREDICTION    = True      # Use tidal constituents for water level
    CONSTANT_WATER_LEVEL    = 0.5       # Fallback if not using tidal prediction (m above MSL)
    MIN_EXTRACTION_DEPTH    = 50.0      # Minimum water depth [m] for wave extraction

    # LUT configuration (only used when DOWNSCALE_METHOD == 'lut')
    # LUT dimensionality:
    #   '3d' -> features (Hs, Tp, Dir); use version003 (wind constant in SWAN)
    #   '4d' -> features (Hs, Tp, Dir, Wind speed); use version004 (5 wind speeds)
    LUT_DIMS                = '4d'
    if LUT_DIMS == '4d':
        LUT_NC_PATH         = Path(r"m:\ews_roi_namur\03_waves_SWAN\04_model_runs\version001_basin_155-178E\lut\version005_cold_full\wavm-waves-D41_200-400_m.nc")   # LUT v005 cold rebuild
        LUT_BCW_PATH        = Path(r"m:\ews_roi_namur\03_waves_SWAN\04_model_runs\version001_basin_155-178E\lut\version005_cold_full\wave_conditions_with_wind.bcw")
    else:
        LUT_NC_PATH         = Path(r"m:\ews_roi_namur\03_waves_SWAN\04_model_runs\version001_basin_155-178E\lut\version003_lut_with_wind\wavm-waves-D41_200-400_m.nc")
        LUT_BCW_PATH        = Path(r"m:\ews_roi_namur\03_waves_SWAN\04_model_runs\version001_basin_155-178E\lut\version003_lut_with_wind\wave_conditions.bcw")
    # Multi-part LUT (v005 = v004 + two fill parts): LUT_NC_PATH / LUT_BCW_PATH may be equal-length
    # lists, one entry per part (BCW length must equal the part's scenario count; same grid).
    # LUT_DIMS = '4d'
    # _LUT_DIR = Path(r"m:\ews_roi_namur\03_waves_SWAN\04_model_runs\version001_basin_155-178E\lut")
    # _V005 = _LUT_DIR / "version005_fill_lowsteepness"
    # LUT_NC_PATH         = [_LUT_DIR / "version004_lut_with_winds_5x" / "wavm-waves-D41_200-400_m.nc",
    #                        _V005 / "part1" / "wavm-waves-D41_200-400_m.nc",
    #                        _V005 / "part2" / "wavm-waves-D41_200-400_m.nc"]
    # LUT_BCW_PATH        = [_LUT_DIR / "version004_lut_with_winds_5x" / "wave_conditions_with_wind.bcw",
    #                        _V005 / "part1" / "wave_conditions_with_wind.bcw",
    #                        _V005 / "part2" / "wave_conditions_with_wind.bcw"]
    LUT_REKEY_HS            = True     # True: re-key query Hs so the LUT's Hs at the offshore point equals the forcing Hs
    LUT_OFFSHORE_LON        = 167.6     # Offshore point for WW3 extraction (deep water)
    LUT_OFFSHORE_LAT        = 9.5       # Should match the LUT domain's offshore boundary
    LUT_METHOD              = 'linear'  # 'linear' (grid-based), 'kdtree', or 'nearest'
    LUT_K                   = 4         # Number of neighbors for kdtree method
    LUT_FALLBACK_WIND       = 7.0       # Constant wind [m/s] when 4D and WW3 has no wind
    
    # Output directory (now includes downscaling method in path)
    output_dir              = get_output_directory(
        area_name=AREA_NAME,
        downscale_method=DOWNSCALE_METHOD,
        lut_method=f"{LUT_METHOD}_{LUT_DIMS}"
    )
    print(f"Output directory: {output_dir}")
    
    # =================================================================
    # INITIALIZE FORECASTER & LOAD TRANSECTS
    # =================================================================
    
    print(f"\nLoading Kwajalein transects from: {transects_shp}")
    forecaster = WaveRunupForecaster(
        beware2_path=beware2_path,
        transect_shapefile=transects_shp,
        downscale_method='direct'
    )
    slope_metadata = forecaster.beware2.set_beach_slope(
        BEWARE_BEACH_SLOPE, method="interpolated")
    print(f"BEWARE slope correction: {slope_metadata}")
    transects_all = forecaster.transects
    print(f"Loaded {len(transects_all)} transects")

    # Load profile matching probabilities and filter transects
    profile_matcher = None
    prob_indices = None
    if USE_PROFILE_MATCHING:
        print(f"\nLoading profile matching from: {PROB_MATCH_MAT}")
        profile_matcher = ProfileMatcher(PROB_MATCH_MAT)

        print(f"\nFiltering transects (mode='{TRANSECT_FILTER_MODE}')...")
        transects, prob_indices = filter_transects(
            transects=transects_all,
            profile_matcher=profile_matcher,
            mode=TRANSECT_FILTER_MODE,
            step=TRANSECT_FILTER_STEP if TRANSECT_FILTER_MODE == 'every_nth' else None,
            ids=TRANSECT_FILTER_IDS if TRANSECT_FILTER_MODE == 'by_id' else None
        )
        if not transects:
            print("ERROR: No transects after filtering. Check transect ID matching.")
            forecaster.close()
            return
    else:
        transects = transects_all

    # Update forecaster transects to filtered set
    forecaster.transects = transects
    print(f"Using {len(transects)} transects for forecast")
    
    # =================================================================
    # PLOT MODEL EXTENT AND BOUNDARY POINTS
    # =================================================================
    
    print("\n" + "="*70)
    print("MODEL SETUP: EXTENT AND BOUNDARY POINTS")
    print("="*70)
    
    plot_model_extent(
        snapwave_template_dir=snapwave_template,
        transects=transects,
        output_dir=output_dir,
        title="Kwajalein SnapWave Model Extent and Boundary Points",
        zoom_box=(166.25, 168.25, 8.25, 9.75)  # Zoomed view around Kwajalein Atoll
    )
    
    # =================================================================
    # STEP 1: FETCH WW3 OFFSHORE FORECAST
    # =================================================================
    
    print("\n" + "="*70)
    print("STEP 1: FETCHING SPATIAL WW3 FORECAST")
    print("="*70)
    
    # Define bounding box around transects (fixed large domain for Kwajalein region)
    lon_min, lon_max = 162.0, 172.0
    lat_min, lat_max = 5.0, 13.0
    
    print(f"  Bounding box: lon=[{lon_min:.4f}, {lon_max:.4f}], "
          f"lat=[{lat_min:.4f}, {lat_max:.4f}]")
    
    spatial_data = forecaster.ww3_fetcher.fetch_forecast_spatial(
        lon_min=lon_min,
        lon_max=lon_max,
        lat_min=lat_min,
        lat_max=lat_max,
        forecast_hours=FORECAST_HOURS,
        historical_days=HISTORICAL_DAYS
    )
    
    if spatial_data is None:
        print("  ERROR: Could not fetch spatial data")
        forecaster.close()
        return
    
    # Save WW3 forecast
    spatial_nc = output_dir / "spatial_wave_forecast.nc"
    spatial_data.to_netcdf(spatial_nc)
    print(f"  Saved: {spatial_nc}")
    
    # =================================================================
    # PREDICT TIDAL WATER LEVELS
    # =================================================================
    
    print("\n  Computing tidal water levels...")
    
    if USE_TIDAL_PREDICTION:
        # Get Kwajalein tidal constituents
        constituents = get_kwajalein_constituents()
        
        # Predict tide for all forecast times
        tide_times = spatial_data['time'].values
        tide_levels = predict_tide(tide_times, constituents)
        
        print(f"  Tidal range: {tide_levels.min():.3f} to {tide_levels.max():.3f} m")
        print(f"  Mean water level: {tide_levels.mean():.3f} m")
    else:
        tide_levels = np.full(len(spatial_data['time']), CONSTANT_WATER_LEVEL)
        print(f"  Using constant water level: {CONSTANT_WATER_LEVEL:.3f} m")
    
    # Create WW3 offshore spatial plots (every 6 hours)
    create_spatial_plots(
        spatial_data=spatial_data,
        transects=transects,
        output_dir=output_dir,
        time_step_hours=6,
        subfolder="01_original_forecast"
    )
    
    # =================================================================
    # STEP 2 & 3: NEARSHORE DOWNSCALING + EXTRACTION AT TRANSECTS
    # =================================================================

    print("\n" + "="*70)
    print(f"STEP 2: RUNNING {DOWNSCALE_METHOD.upper()} DOWNSCALING")
    print("="*70)

    snapwave_data = None
    lut_result = None
    transect_wave_data = {}

    if DOWNSCALE_METHOD == 'snapwave':
        # ----- SnapWave (dynamic model) workflow -----
        snapwave_run_dir = output_dir / "02_snapwave"

        if snapwave_template.exists():
            start_time = pd.to_datetime(spatial_data['time'].values[0])

            prepare_snapwave_inputs(
                spatial_data=spatial_data,
                snapwave_template_dir=snapwave_template,
                snapwave_run_dir=snapwave_run_dir,
                start_time=start_time,
                water_levels=tide_levels if USE_TIDAL_PREDICTION else None,
                constant_dspr=20.0,
                constant_wl=CONSTANT_WATER_LEVEL,
                coarsening_factor=COARSENING_FACTOR,
                write_windlist=True,
                wind_speed_range=(5.0, 10.0),
                wind_dir_range=(50.0, 90.0)
            )

            if USE_TIDAL_PREDICTION:
                print(f"  SnapWave using time-varying tidal water levels")
            else:
                print(f"  SnapWave using constant water level: {CONSTANT_WATER_LEVEL:.3f} m")

            success = run_snapwave(snapwave_run_dir, snapwave_exe)

            if success:
                snapwave_data = xr.open_dataset(snapwave_run_dir / "snapwave_map.nc")
                print(f"  Loaded SnapWave results: {snapwave_run_dir / 'snapwave_map.nc'}")

                create_comparison_plots(
                    spatial_data=spatial_data,
                    snapwave_data=snapwave_data,
                    transects=transects,
                    output_dir=output_dir,
                    n_snapshots=6,
                    subfolder="03_downscaled_forecast",
                    zoom_box=(166.85, 167.80, 8.65, 9.45)
                )

                # Extract at transects
                print("\n  Extracting SnapWave results at transect locations...")
                try:
                    transect_wave_data = extract_snapwave_at_transects(
                        snapwave_data=snapwave_data,
                        spatial_data=spatial_data,
                        transects=transects,
                        min_depth=MIN_EXTRACTION_DEPTH
                    )
                    for t_id, data in transect_wave_data.items():
                        print(f"    {t_id}: Hs={np.nanmean(data['hs']):.2f}\u00b1{np.nanstd(data['hs']):.2f}m, "
                              f"Tp={np.nanmean(data['tp']):.1f}\u00b1{np.nanstd(data['tp']):.1f}s")
                except Exception as e:
                    print(f"  ERROR extracting from SnapWave: {e}")
                    transect_wave_data = {}
            else:
                print("  SnapWave failed - will use WW3 offshore data")
        else:
            print(f"  WARNING: SnapWave template not found: {snapwave_template}")

    elif DOWNSCALE_METHOD == 'lut':
        # ----- LUT (lookup table) workflow -----
        print(f"  LUT file(s): {LUT_NC_PATH}")

        include_wind = (LUT_DIMS == '4d')
        lut_context = load_lut(
            lut_nc_path=LUT_NC_PATH,
            bcw_path=LUT_BCW_PATH,
            include_wind=include_wind,
        )
        print(f"  LUT loaded as {lut_context['n_dims']}D")

        hs_at_query_cell = None
        if LUT_REKEY_HS:
            hs_at_query_cell = lut_values_at_point(
                lut_context, LUT_OFFSHORE_LON, LUT_OFFSHORE_LAT, role='hs'
            )

        # Extract WW3 forcing at offshore point (with wind if 4D)
        lut_times, lut_forcing = extract_ww3_offshore_forcing(
            spatial_data=spatial_data,
            offshore_lon=LUT_OFFSHORE_LON,
            offshore_lat=LUT_OFFSHORE_LAT,
            coarsening_factor=COARSENING_FACTOR,
            include_wind=include_wind,
            fallback_wind=LUT_FALLBACK_WIND,
        )

        # Run LUT interpolation (pass output_dir to save missing conditions report)
        lut_result = run_lut_downscaling(
            lut_context=lut_context,
            times=lut_times,
            forcing=lut_forcing,
            method=LUT_METHOD,
            k=LUT_K,
            output_dir=output_dir,
            hs_at_query_cell=hs_at_query_cell,
        )

        # Save LUT output netCDF
        lut_output_dir = output_dir / "02_lut"
        lut_output_dir.mkdir(parents=True, exist_ok=True)
        save_output_netcdf(
            out_path=lut_output_dir / "lut_estimate.nc",
            times=lut_result['times'],
            maps_dict=lut_result['maps_dict'],
            lats=lut_result['lats'],
            lons=lut_result['lons'],
            grid_dims=lut_result['grid_dims']
        )

        # Create WW3 vs LUT comparison plots (same style as SnapWave)
        lut_method_label = f"LUT {LUT_METHOD.capitalize()}"
        create_lut_spatial_plots(
            lut_result=lut_result,
            spatial_data=spatial_data,
            transects=transects,
            output_dir=output_dir,
            method_label=lut_method_label,
            n_snapshots=6,
            subfolder="03_downscaled_forecast",
            hs_vmax=3.0,
            zoom_box=(166.85, 167.80, 8.65, 9.45)
        )

        # Extract at transects
        print("\n  Extracting LUT results at transect locations...")
        transect_wave_data = extract_lut_at_transects(
            lut_result=lut_result,
            transects=transects,
            min_depth=MIN_EXTRACTION_DEPTH
        )

        for t_id, data in transect_wave_data.items():
            print(f"    {t_id}: Hs={np.nanmean(data['hs']):.2f}\u00b1{np.nanstd(data['hs']):.2f}m, "
                  f"Tp={np.nanmean(data['tp']):.1f}\u00b1{np.nanstd(data['tp']):.1f}s")

        for _ds in lut_context['datasets']:
            _ds.close()

    else:
        raise ValueError(f"Unknown DOWNSCALE_METHOD: '{DOWNSCALE_METHOD}'. Use 'snapwave' or 'lut'.")

    # Fallback to WW3 if downscaling produced no data
    if not transect_wave_data:
        print("  Using WW3 offshore data at transect locations (fallback)")
        for transect in transects:
            lon_idx = np.argmin(np.abs(spatial_data['lon'].values - transect.longitude))
            lat_idx = np.argmin(np.abs(spatial_data['lat'].values - transect.latitude))

            hs_ts = spatial_data['hs'].isel(lon=lon_idx, lat=lat_idx).values.flatten()
            tp_ts = spatial_data['tp'].isel(lon=lon_idx, lat=lat_idx).values.flatten()
            times = spatial_data['time'].values

            transect_wave_data[transect.id] = {
                'time': times,
                'hs': hs_ts,
                'tp': tp_ts,
                'lon': transect.longitude,
                'lat': transect.latitude
            }
    
    # =================================================================
    # STEP 4: COMPUTE WAVE RUNUP USING BEWARE2
    # =================================================================
    
    print("\n" + "="*70)
    print("STEP 4: COMPUTING WAVE RUNUP (BEWARE2)")
    print("="*70)

    if USE_PROFILE_MATCHING and profile_matcher is not None:
        print(f"  Using probability-weighted BEWARE2 ({profile_matcher.n_cr2} CR2 profiles)")
        if COMPUTE_R2_PERCENTILES:
            n_estimates = forecaster.beware2.r2_data.shape[0]
            print(f"  Computing R2 uncertainty envelope from {n_estimates} replicate estimates")
    else:
        print(f"  Using single profile index: {BEWARE2_PROFILE_IDX}")

    # Interpolate tide levels to match transect data times
    print(f"\n  Interpolating tidal water levels to transect timesteps...")

    # Extract offshore WW3 data for each transect (for CSV comparison)
    ww3_offshore_data = {}
    if spatial_data is not None:
        for transect in transects:
            lon_idx = np.argmin(np.abs(spatial_data['lon'].values - transect.longitude))
            lat_idx = np.argmin(np.abs(spatial_data['lat'].values - transect.latitude))
            hs_ts = spatial_data['hs'].isel(lon=lon_idx, lat=lat_idx).values.flatten()
            tp_ts = spatial_data['tp'].isel(lon=lon_idx, lat=lat_idx).values.flatten()
            ww3_offshore_data[transect.id] = {'hs': hs_ts, 'tp': tp_ts}

    all_results = []

    for ti, transect in enumerate(transects):
        wave_data = transect_wave_data[transect.id]
        n_times = len(wave_data['time'])

        # Interpolate tidal water levels to match wave data times
        if USE_TIDAL_PREDICTION:
            tide_times_numeric = tide_times.astype('datetime64[s]').astype(float)
            wave_times_numeric = wave_data['time'].astype('datetime64[s]').astype(float)
            wl_array = np.interp(wave_times_numeric, tide_times_numeric, tide_levels)
        else:
            wl_array = np.full(n_times, CONSTANT_WATER_LEVEL)

        # Handle NaN timesteps (e.g., from sparse LUT grid or shallow extraction depth)
        # Fall back to offshore WW3 conditions where downscaled data is NaN
        hs_arr = wave_data['hs'].copy()
        tp_arr = wave_data['tp'].copy()
        offshore = ww3_offshore_data.get(transect.id, {})
        hs_offshore = offshore.get('hs', np.full(n_times, np.nan))
        tp_offshore = offshore.get('tp', np.full(n_times, np.nan))

        nan_mask = ~np.isfinite(hs_arr) | ~np.isfinite(tp_arr) | (hs_arr <= 0)
        n_fallback = nan_mask.sum()
        if n_fallback > 0 and len(hs_offshore) >= n_times:
            hs_arr[nan_mask] = hs_offshore[nan_mask] if len(hs_offshore) == n_times else hs_offshore[:n_times][nan_mask]
            tp_arr[nan_mask] = tp_offshore[nan_mask] if len(tp_offshore) == n_times else tp_offshore[:n_times][nan_mask]
            print(f"  {transect.id}: Filled {n_fallback}/{n_times} NaN timesteps with offshore WW3 conditions")

        valid = np.isfinite(hs_arr) & np.isfinite(tp_arr) & (hs_arr > 0)

        # Initialize result arrays
        r2_median = np.full(n_times, np.nan)
        r2_q25    = np.full(n_times, np.nan)
        r2_q75    = np.full(n_times, np.nan)
        r2_low    = np.full(n_times, np.nan)
        r2_high   = np.full(n_times, np.nan)
        r2_mean   = np.full(n_times, np.nan)
        r2_std    = np.full(n_times, np.nan)
        has_envelope = False

        if valid.any():
            if USE_PROFILE_MATCHING and profile_matcher is not None and prob_indices is not None:
                # GMIND condition lookup (Van Dongeren et al. 2024): retains all 8
                # bounding conditions as separate distribution samples.
                prob_idx = prob_indices[ti]
                r2_result = profile_matcher.query_runup_weighted(
                    hs=hs_arr[valid],
                    tp=tp_arr[valid],
                    wl=wl_array[valid],
                    transect_idx=prob_idx,
                    beware2_db=forecaster.beware2,
                    method='gmind'
                )
                r2_median[valid] = r2_result['r2_median']
                r2_q25[valid]    = r2_result['r2_q25']
                r2_q75[valid]    = r2_result['r2_q75']
                r2_low[valid]    = r2_result['r2_low']
                r2_high[valid]   = r2_result['r2_high']
                r2_mean[valid]   = r2_result['r2_mean']
                # Std from spread of 5 estimates
                r2_std[valid] = (r2_result['r2_high'] - r2_result['r2_low']) / 2.0
                has_envelope = True
            else:
                # Single-profile BEWARE2 query (fallback)
                r2_mean_v, r2_std_v = forecaster.beware2.query_runup(
                    hs=hs_arr[valid],
                    tp=tp_arr[valid],
                    wl=wl_array[valid],
                    profile_idx=BEWARE2_PROFILE_IDX,
                    method='linear'
                )
                r2_mean[valid] = r2_mean_v
                r2_std[valid] = r2_std_v

        n_valid = valid.sum()
        if n_valid > 0:
            env_info = ""
            if has_envelope:
                spread = np.nanmean(r2_high[valid] - r2_low[valid])
                env_info = f", spread={spread:.3f}m"
            r2_disp = r2_median if has_envelope else r2_mean
            print(f"  {transect.id}: R2% = {np.nanmin(r2_disp):.2f} - {np.nanmax(r2_disp):.2f} m, "
                  f"WL = {wl_array.min():.2f} - {wl_array.max():.2f} m "
                  f"({n_valid}/{n_times} valid){env_info}")
        else:
            print(f"  {transect.id}: No valid wave data (all NaN or zero)")

        for i in range(n_times):
            row = {
                'transect_id': transect.id,
                'time': wave_data['time'][i],
                'hs': hs_arr[i],
                'tp': tp_arr[i],
                'hs_offshore': hs_offshore[i] if i < len(hs_offshore) else np.nan,
                'tp_offshore': tp_offshore[i] if i < len(tp_offshore) else np.nan,
                'wl': wl_array[i],
                'r2_mean': r2_mean[i],
                'r2_std': r2_std[i],
                'r2_median': r2_median[i],
                'r2_q25': r2_q25[i],
                'r2_q75': r2_q75[i],
                'r2_low': r2_low[i],
                'r2_high': r2_high[i],
                'lon': transect.longitude,
                'lat': transect.latitude
            }
            all_results.append(row)
    
    df = pd.DataFrame(all_results)
    
    # Save combined results
    output_csv = output_dir / "kwajalein_runup_forecast.csv"
    df.to_csv(output_csv, index=False)
    print(f"\n  Saved combined results: {output_csv}")
    
    # Save individual transect CSVs
    print("\n" + "="*70)
    print("SAVING INDIVIDUAL TRANSECT RESULTS")
    print("="*70)
    
    for transect_id in df['transect_id'].unique():
        transect_dir = output_dir / transect_id
        transect_dir.mkdir(exist_ok=True)
        
        transect_df = df[df['transect_id'] == transect_id]
        transect_csv = transect_dir / f"{transect_id}_runup_forecast.csv"
        transect_df.to_csv(transect_csv, index=False)
        print(f"  {transect_id}: {transect_csv}")
    
    # =================================================================
    # STEP 5: CREATE TRANSECT VISUALIZATIONS
    # =================================================================
    
    print("\n" + "="*70)
    print("STEP 5: CREATING TRANSECT VISUALIZATIONS")
    print("="*70)
    
    # Use mean water level for visualization reference line
    mean_water_level = tide_levels.mean() if USE_TIDAL_PREDICTION else CONSTANT_WATER_LEVEL
    
    # Build downscale label for transect plots
    if DOWNSCALE_METHOD == 'lut':
        ds_label = f"LUT {LUT_METHOD.capitalize()} Nearshore"
    else:
        ds_label = 'SnapWave Nearshore'

    _now = pd.Timestamp.utcnow()

    create_transect_visualizations(
        df=df,
        spatial_data=spatial_data,
        snapwave_data=snapwave_data,
        transects=transects,
        output_dir=output_dir,
        water_level=float(mean_water_level),
        downscaled_wave_data=transect_wave_data if DOWNSCALE_METHOD == 'lut' else None,
        downscale_label=ds_label,
        zoom_box=(166.85, 167.80, 8.65, 9.45),
        lut_result=lut_result,
        all_transects=transects_all,
        now_time=_now,
    )

    _prob_idx_map = (
        {transects[ti].id: prob_indices[ti] for ti in range(len(transects))}
        if USE_PROFILE_MATCHING and prob_indices is not None else None
    )
    create_twl_histogram(
        df=df,
        transects=transects,
        output_dir=output_dir,
        now_time=_now,
        beware2_db=forecaster.beware2 if USE_PROFILE_MATCHING else None,
        profile_matcher=profile_matcher if USE_PROFILE_MATCHING else None,
        transect_prob_indices=_prob_idx_map,
    )

    # =================================================================
    # STEP 6: PROFILE MATCHING IMAGES & PROBABILITY SUMMARIES
    # =================================================================

    if USE_PROFILE_MATCHING and profile_matcher is not None:
        print("\n" + "="*70)
        print("STEP 6: PROFILE MATCHING VISUALIZATIONS")
        print("="*70)

        # Copy matched profile images to transect folders
        print("\n  Copying profile matching images...")
        copy_profile_images(
            transects=transects,
            profile_image_dir=PROFILE_IMAGE_DIR,
            output_dir=output_dir,
            prefix="Kwaj",
            version="v1"
        )

        # Create probability summary bar charts per transect
        print("  Creating probability summary plots...")
        for ti, transect in enumerate(transects):
            prob_idx = prob_indices[ti]
            create_probability_summary(
                profile_matcher=profile_matcher,
                transect_idx=prob_idx,
                transect_id=transect.id,
                output_dir=output_dir,
                top_n=10
            )
        print(f"  Generated probability summaries for {len(transects)} transects")

    # =================================================================
    # SUMMARY
    # =================================================================

    forecaster.close()
    
    print("\n" + "="*70)
    print("KWAJALEIN FORECAST COMPLETED")
    print("="*70)
    print(f"\nOutput directory: {output_dir}")
    print("\nGenerated files:")
    print("  - model_extent_boundary_points.png (model setup overview)")
    print("  - kwajalein_runup_forecast.csv (combined data)")
    print("  - spatial_wave_forecast.nc (WW3 gridded data)")
    print("  - 01_original_forecast/ (WW3 spatial maps)")
    if DOWNSCALE_METHOD == 'snapwave' and snapwave_data is not None:
        print("  - 02_snapwave/ (SnapWave model files)")
        print("  - 03_downscaled_forecast/ (comparison maps)")
    elif DOWNSCALE_METHOD == 'lut':
        print("  - 02_lut/ (LUT output netCDF)")
        print(f"  - 03_downscaled_forecast/ (LUT {LUT_METHOD} spatial maps)")
    print(f"  - Downscaling method: {DOWNSCALE_METHOD}")
    print(f"  - Individual transect folders: {len(transects)} transects")
    if USE_PROFILE_MATCHING:
        print(f"  - Profile matching: probability-weighted ({profile_matcher.n_cr2} CR2 profiles)")
        print(f"  - Transect filter: {TRANSECT_FILTER_MODE}" +
              (f" (step={TRANSECT_FILTER_STEP})" if TRANSECT_FILTER_MODE == 'every_nth' else ""))
        if COMPUTE_R2_PERCENTILES:
            print(f"  - R2 uncertainty envelope: r2_low, r2_high (from {forecaster.beware2.r2_data.shape[0]} replicates)")
    print("\nForecast covers:")
    print(f"  - Time period: {FORECAST_HOURS} hours + {HISTORICAL_DAYS} day history")
    if USE_TIDAL_PREDICTION:
        print(f"  - Water level: Tidal prediction ({tide_levels.min():.2f} to {tide_levels.max():.2f} m)")
    else:
        print(f"  - Water level: Constant {CONSTANT_WATER_LEVEL} m above MSL")
    print(f"  - Transects: {transects[0].id} to {transects[-1].id}")


if __name__ == "__main__":
    main()
