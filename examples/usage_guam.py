"""
Guam Wave Runup Forecasting Application
========================================

Wave runup forecasting system for Guam using WW3 and BEWARE2.

Usage:
    python usage_guam.py
"""

import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from datetime import datetime

# Import forecasting tools
from beware_ews import (
    WaveRunupForecaster,
    create_transect_visualizations,
    create_spatial_plots,
    create_comparison_plots,
    prepare_snapwave_inputs,
    run_snapwave,
    extract_snapwave_at_transects,
    predict_tide,
    get_guam_constituents
)

def get_output_directory(area_name: str = "guam", base_dir: str = r"m:\ews_roi_namur\04_flooding_BEWARE\04_model_runs") -> Path:
    """Create timestamped output directory for forecasts.
    
    Parameters
    ----------
    area_name : str
        Name of the area (e.g., 'kwajalein', 'guam')
    base_dir : str
        Base directory for model runs
    """
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)
    
    date_str = datetime.now().strftime("%Y%m%d")
    
    # Find next simulation number for this area
    existing_sims = list(base_path.glob(f"{date_str}_{area_name}_simulation*"))
    sim_numbers = []
    for sim in existing_sims:
        try:
            num = int(sim.name.split('_simulation')[1])
            sim_numbers.append(num)
        except (IndexError, ValueError):
            pass
    
    next_num = max(sim_numbers) + 1 if sim_numbers else 1
    output_dir = base_path / f"{date_str}_{area_name}_simulation{next_num:03d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return output_dir


def main():
    """Run Guam wave runup forecast."""
    print("\n" + "="*70)
    print("GUAM - WAVE RUNUP FORECASTING SYSTEM")
    print("="*70)
    
    # =================================================================
    # GUAM-SPECIFIC CONFIGURATION
    # =================================================================
    
    # Area name
    AREA_NAME = "guam"
    
    # Output directory
    output_dir = get_output_directory(area_name=AREA_NAME)
    print(f"Output directory: {output_dir}")
    
    # Guam file paths
    beware2_path = r"m:\ews_roi_namur\01_data\BEWARE2data.nc"
    transects_shp = r'm:\ews_roi_namur\04_flooding_BEWARE\03_model_setup\input\guam_transects.shp'
    snapwave_template = Path(r"m:\ews_roi_namur\03_waves_snapwave\03_model_setup\snapwave\02_guam")
    snapwave_exe = r"d:\Git\SnapWave\SnapWave\x64\Release\snapwave.exe"
    
    # Forecast configuration
    FORECAST_HOURS = 168  # 7 days
    HISTORICAL_DAYS = 1   # 1 day history
    BEWARE2_PROFILE_IDX = 0
    COARSENING_FACTOR = 3  # 3-hourly for SnapWave (from hourly WW3)
    USE_TIDAL_PREDICTION = True  # Use tidal constituents for water level
    CONSTANT_WATER_LEVEL = 0.5   # Fallback if not using tidal prediction (m above MSL)
    MIN_EXTRACTION_DEPTH = 50.0  # Minimum water depth [m] for SnapWave extraction
    
    # =================================================================
    # INITIALIZE FORECASTER & LOAD TRANSECTS
    # =================================================================
    
    print(f"\nLoading Guam transects from: {transects_shp}")
    forecaster = WaveRunupForecaster(
        beware2_path=beware2_path,
        transect_shapefile=transects_shp,
        downscale_method='direct'
    )
    transects = forecaster.transects
    print(f"Loaded {len(transects)} transects")
    
    # =================================================================
    # STEP 1: FETCH WW3 OFFSHORE FORECAST
    # =================================================================
    
    print("\n" + "="*70)
    print("STEP 1: FETCHING SPATIAL WW3 FORECAST")
    print("="*70)
    
    # Define bounding box around transects
    lons = [t.longitude for t in transects]
    lats = [t.latitude for t in transects]
    buffer = 0.5
    lon_min, lon_max = min(lons) - buffer, max(lons) + buffer
    lat_min, lat_max = min(lats) - buffer, max(lats) + buffer
    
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
        # Get Guam tidal constituents
        constituents = get_guam_constituents()
        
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
    # STEP 2: RUN SNAPWAVE NEARSHORE DOWNSCALING
    # =================================================================
    
    print("\n" + "="*70)
    print("STEP 2: RUNNING SNAPWAVE DOWNSCALING")
    print("="*70)
    
    snapwave_data = None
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
            coarsening_factor=COARSENING_FACTOR
        )
        
        if USE_TIDAL_PREDICTION:
            print(f"  SnapWave using time-varying tidal water levels")
        else:
            print(f"  SnapWave using constant water level: {CONSTANT_WATER_LEVEL:.3f} m")
        
        success = run_snapwave(snapwave_run_dir, snapwave_exe)
        
        if success:
            snapwave_data = xr.open_dataset(snapwave_run_dir / "snapwave_map.nc")
            print(f"  Loaded SnapWave results: {snapwave_run_dir / 'snapwave_map.nc'}")
            
            # Create comparison plots
            create_comparison_plots(
                spatial_data=spatial_data,
                snapwave_data=snapwave_data,
                transects=transects,
                output_dir=output_dir,
                n_snapshots=6,
                subfolder="03_downscaled_forecast"
            )
        else:
            print("  SnapWave failed - will use WW3 offshore data")
    else:
        print(f"  WARNING: SnapWave template not found: {snapwave_template}")
    
    # =================================================================
    # STEP 3: EXTRACT NEARSHORE CONDITIONS AT TRANSECTS
    # =================================================================
    
    print("\n" + "="*70)
    print("STEP 3: EXTRACTING NEARSHORE CONDITIONS AT TRANSECTS")
    print("="*70)
    
    transect_wave_data = {}
    
    if snapwave_data is not None:
        print("  Using SnapWave downscaled data at transect locations")
        try:
            transect_wave_data = extract_snapwave_at_transects(
                snapwave_data=snapwave_data,
                spatial_data=spatial_data,
                transects=transects,
                min_depth=MIN_EXTRACTION_DEPTH
            )
            
            for t_id, data in transect_wave_data.items():
                print(f"    {t_id}: Hs={data['hs'].mean():.2f}±{data['hs'].std():.2f}m, "
                      f"Tp={data['tp'].mean():.1f}±{data['tp'].std():.1f}s")
        except Exception as e:
            print(f"  ERROR extracting from SnapWave: {e}")
            print("  Will fall back to WW3 data for BEWARE2 runup calculation")
            # Keep snapwave_data for visualization, but clear extracted data
            transect_wave_data = {}
    
    # Fallback to WW3 if SnapWave extraction failed
    if not transect_wave_data:
        print("  Using WW3 offshore data at transect locations")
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
    
    # Interpolate tide levels to match transect data times
    print(f"\n  Interpolating tidal water levels to transect timesteps...")
    
    all_results = []
    
    for transect in transects:
        wave_data = transect_wave_data[transect.id]
        n_times = len(wave_data['time'])
        
        # Interpolate tidal water levels to match wave data times
        if USE_TIDAL_PREDICTION:
            tide_times_numeric = tide_times.astype('datetime64[s]').astype(float)
            wave_times_numeric = wave_data['time'].astype('datetime64[s]').astype(float)
            wl_array = np.interp(wave_times_numeric, tide_times_numeric, tide_levels)
        else:
            wl_array = np.full(n_times, CONSTANT_WATER_LEVEL)
        
        r2_mean, r2_std = forecaster.beware2.query_runup(
            hs=wave_data['hs'],
            tp=wave_data['tp'],
            wl=wl_array,
            profile_idx=BEWARE2_PROFILE_IDX,
            method='linear'
        )
        
        print(f"  {transect.id}: R2% = {r2_mean.min():.2f} - {r2_mean.max():.2f} m, "
              f"WL = {wl_array.min():.2f} - {wl_array.max():.2f} m")
        
        for i in range(n_times):
            all_results.append({
                'transect_id': transect.id,
                'time': wave_data['time'][i],
                'hs': wave_data['hs'][i],
                'tp': wave_data['tp'][i],
                'wl': wl_array[i],
                'r2_mean': r2_mean[i],
                'r2_std': r2_std[i],
                'lon': transect.longitude,
                'lat': transect.latitude
            })
    
    df = pd.DataFrame(all_results)
    
    # Save combined results
    output_csv = output_dir / "guam_runup_forecast.csv"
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
    
    create_transect_visualizations(
        df=df,
        spatial_data=spatial_data,
        snapwave_data=snapwave_data,
        transects=transects,
        output_dir=output_dir,
        water_level=float(mean_water_level)
    )
    
    # =================================================================
    # SUMMARY
    # =================================================================
    
    forecaster.close()
    
    print("\n" + "="*70)
    print("GUAM FORECAST COMPLETED")
    print("="*70)
    print(f"\nOutput directory: {output_dir}")
    print("\nGenerated files:")
    print("  - guam_runup_forecast.csv (combined data)")
    print("  - spatial_wave_forecast.nc (WW3 gridded data)")
    print("  - 01_original_forecast/ (WW3 spatial maps)")
    if snapwave_data is not None:
        print("  - 02_snapwave/ (SnapWave model files)")
        print("  - 03_downscaled_forecast/ (comparison maps)")
    print(f"  - Individual transect folders: {len(transects)} transects")
    print("\nForecast covers:")
    print(f"  - Time period: {FORECAST_HOURS} hours + {HISTORICAL_DAYS} day history")
    if USE_TIDAL_PREDICTION:
        print(f"  - Water level: Tidal prediction ({tide_levels.min():.2f} to {tide_levels.max():.2f} m)")
    else:
        print(f"  - Water level: Constant {CONSTANT_WATER_LEVEL} m above MSL")
    print(f"  - Transects: {transects[0].id} to {transects[-1].id}")


if __name__ == "__main__":
    main()
