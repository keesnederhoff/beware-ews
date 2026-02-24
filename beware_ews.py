"""
BEWARE2 Wave Runup Forecasting Tool
========================================

This module provides functionality to:
1. Fetch NOAA WaveWatch III forecast data (Hs, Tp, direction)
2. Downscale offshore conditions to coastal transects
3. Query BEWARE2 database for reef wave runup estimates

Author: Generated for coastal hazard applications
"""

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator
from scipy.spatial import cKDTree
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime, timedelta
import geopandas as gpd
from pathlib import Path
import warnings


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class WaveConditions:
    """Container for wave conditions at a point or transect."""
    time: np.ndarray  # datetime64 array
    hs: np.ndarray    # Significant wave height [m]
    tp: np.ndarray    # Peak period [s]
    dp: np.ndarray    # Peak direction [degrees, coming from]
    longitude: float
    latitude: float
    
    def __repr__(self):
        return (f"WaveConditions(lon={self.longitude:.2f}, lat={self.latitude:.2f}, "
                f"n_times={len(self.time)}, Hs_range=[{self.hs.min():.1f}-{self.hs.max():.1f}]m)")


@dataclass
class Transect:
    """Coastal transect definition."""
    id: str
    longitude: float
    latitude: float
    orientation: float  # Shore-normal direction [degrees]
    geometry: Any = None  # Optional shapely geometry
    
    def __repr__(self):
        return f"Transect(id={self.id}, lon={self.longitude:.4f}, lat={self.latitude:.4f})"


@dataclass
class RunupResult:
    """Wave runup results from BEWARE2."""
    transect_id: str
    time: np.ndarray
    r2_mean: np.ndarray      # Mean R2% runup [m above SWL]
    r2_std: np.ndarray       # Std of R2% estimates [m]
    hs_input: np.ndarray     # Input Hs used
    tp_input: np.ndarray     # Input Tp used
    wl_input: np.ndarray     # Input water level used
    rrp_id: str              # Representative Reef Profile ID used


# =============================================================================
# WaveWatch III Data Fetching
# =============================================================================

class WW3Fetcher:
    """
    Fetches WaveWatch III forecast data from NOAA NOMADS.
    
    Available products:
    - Global 0.5° resolution (glo_30m)
    - Regional higher resolution grids
    
    Data source: NOAA NCEP NOMADS OPeNDAP
    """
    
    # PacIOOS THREDDS - Best for Pacific region (primary source)
    PACIOOS_URL = "https://pae-paha.pacioos.hawaii.edu/thredds/dodsC/ww3_global/WaveWatch_III_Global_Wave_Model_best.ncd"
    
    # NOAA CoastWatch ERDDAP - Reliable backup
    ERDDAP_URL = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/NWW3_Global_Best"
    
    # NOAA NOMADS OPeNDAP endpoints (backup)
    BASE_URL = "https://nomads.ncep.noaa.gov/dods/wave"
    
    # Alternative: NCEI THREDDS (more stable)
    NCEI_URL = "https://www.ncei.noaa.gov/thredds/dodsC/model-gfs-g4-anl-files"
    
    def __init__(self, product: str = "gfswave"):
        """
        Initialize WW3 fetcher.
        
        Parameters
        ----------
        product : str
            WW3 product name. Options:
            - 'gfswave' : Global GFS Wave model
            - 'nww3' : Multi-grid wave model
        """
        self.product = product
        self._dataset = None
        
    def _get_latest_url(self) -> str:
        """Construct URL for latest available forecast."""
        # Try different URL patterns
        today = datetime.utcnow()
        date_str = today.strftime("%Y%m%d")
        
        # Pattern 1: New NOMADS structure
        urls = [
            f"{self.BASE_URL}/gfs/gfs.{date_str}/00/wave/gridded/gfswave.global.0p16.f000.grib2",
            f"{self.BASE_URL}/gfs/gfs{date_str}/gfs_wave_{date_str}_00z",
            f"{self.BASE_URL}/gfswave/gfswave.{date_str}/00z",
        ]
        
        return urls[0]
    
    def _get_all_possible_urls(self) -> List[str]:
        """Get all possible URLs to try."""
        today = datetime.utcnow()
        yesterday = today - timedelta(days=1)
        
        urls = []
        
        # Primary source: PacIOOS THREDDS (best for Pacific region like Kwajalein)
        urls.append(self.PACIOOS_URL)
        
        # Secondary source: ERDDAP (reliable global coverage)
        urls.append(self.ERDDAP_URL)
        
        # Backup: NOMADS with multiple date/pattern combinations
        for date in [today, yesterday]:
            date_str = date.strftime("%Y%m%d")
            year = date.strftime("%Y")
            month = date.strftime("%m")
            
            # Try multiple URL patterns
            urls.extend([
                # Pattern 1: Current NOMADS structure
                f"{self.BASE_URL}/gfs/gfs{date_str}/gfs_wave_{date_str}_00z",
                # Pattern 2: Alternative structure
                f"{self.BASE_URL}/wave/gfswave.{date_str}/00z",
                # Pattern 3: Older structure
                f"{self.BASE_URL}/gfswave/gfs{date_str}/gfs_wave_{date_str}_00z",
            ])
        
        return urls
    
    def fetch_forecast(
        self,
        longitude: float,
        latitude: float,
        forecast_hours: int = 48,
        historical_days: int = 0,
        variables: List[str] = None
    ) -> WaveConditions:
        """
        Fetch WW3 forecast for a specific location.
        
        Parameters
        ----------
        longitude : float
            Longitude in degrees (-180 to 180 or 0 to 360)
        latitude : float
            Latitude in degrees (-90 to 90)
        forecast_hours : int
            Number of forecast hours into the future to retrieve (default: 48)
        historical_days : int
            Number of days in the past to retrieve (default: 0)
        variables : list
            Variables to fetch. Default: ['htsgwsfc', 'perpwsfc', 'dirpwsfc']
            
        Returns
        -------
        WaveConditions
            Wave conditions time series at the requested location
        """
        if variables is None:
            variables = ['htsgwsfc', 'perpwsfc', 'dirpwsfc']  # Hs, Tp, Dp
        
        # Try multiple URLs
        urls_to_try = self._get_all_possible_urls()
        
        for url in urls_to_try:
            try:
                print(f"Trying: {url}")
                ds = xr.open_dataset(url, engine='netcdf4', decode_timedelta=False)
                print(f"✓ Successfully connected to: {url}")
                break
            except Exception as e:
                print(f"✗ Failed: {str(e)[:100]}")
                continue
        else:
            # All URLs failed
            print("All data sources failed. Using synthetic data for testing.")
            return self._fetch_from_alternative(longitude, latitude, forecast_hours)
        
        try:
            # Normalize longitude to dataset convention
            if 'lon' in ds.dims:
                lon_name, lat_name = 'lon', 'lat'
            elif 'longitude' in ds.dims:
                lon_name, lat_name = 'longitude', 'latitude'
            else:
                # ERDDAP typically uses these
                lon_name, lat_name = 'longitude', 'latitude'
            
            ds_lon = ds[lon_name].values
            if ds_lon.max() > 180:
                # Dataset uses 0-360
                if longitude < 0:
                    longitude = longitude + 360
            
            # Select nearest point and time range
            # Get available times and select window from (now - historical_days) to (now + forecast_hours)
            ds_times = ds['time'].values
            
            # Find current time in dataset
            now = np.datetime64('now', 'ns')
            time_diffs = np.abs(ds_times - now)
            now_idx = np.argmin(time_diffs)
            
            # Calculate start time: now - historical_days
            if len(ds_times) > 1:
                time_step_hours = (ds_times[1] - ds_times[0]) / np.timedelta64(1, 'h')
                historical_steps = int((historical_days * 24) / time_step_hours)
                start_idx = max(0, now_idx - historical_steps)
                
                # Calculate total timesteps: historical + current + forecast
                total_hours = historical_days * 24 + forecast_hours
                n_times = min(int(total_hours / time_step_hours) + 1, len(ds_times) - start_idx)
            else:
                start_idx = 0
                n_times = 1
            
            start_time = ds_times[start_idx]
            end_time = ds_times[min(start_idx + n_times - 1, len(ds_times) - 1)]
            print(f"  Time range: {start_time} to {end_time}")
            print(f"  Available times: {len(ds_times)}, requesting {n_times} timesteps ({historical_days} days history + {forecast_hours/24:.1f} days forecast)")
            
            ds_point = ds.sel(
                {lon_name: longitude, lat_name: latitude},
                method='nearest'
            ).isel(time=slice(start_idx, start_idx + n_times))
            
            # Print forecast resolution information
            lon_res = np.diff(ds[lon_name].values).mean() if len(ds[lon_name].values) > 1 else 0
            lat_res = np.diff(ds[lat_name].values).mean() if len(ds[lat_name].values) > 1 else 0
            time_res = np.diff(ds_times[:10]).mean() if len(ds_times) > 1 else np.timedelta64(0)
            print(f"  Forecast resolution: {abs(lon_res):.3f}° lon × {abs(lat_res):.3f}° lat, "
                  f"time step: {time_res / np.timedelta64(1, 'h'):.1f} hours")
            
            # Extract variables - try different naming conventions
            # PacIOOS uses: Significant_height_of_combined_wind_waves_and_swell_surface (or hs)
            # ERDDAP uses: Thgt (wave height), Tper (period), Tdir (direction)
            # NOMADS uses: htsgwsfc, perpwsfc, dirpwsfc
            var_mapping = {
                'hs': ['hs', 'Significant_height_of_combined_wind_waves_and_swell_surface', 
                       'Thgt', 'htsgwsfc', 'swh', 'significant_wave_height'],
                'tp': ['tp', 'Primary_wave_mean_period_surface', 'peak_period',
                       'Tper', 'perpwsfc', 'pp1d', 'peak_wave_period'],
                'dp': ['dir', 'Primary_wave_direction_surface', 'mean_wave_direction',
                       'Tdir', 'dirpwsfc', 'dp', 'peak_wave_direction']
            }
            
            # Find available variables
            hs, tp, dp = None, None, None
            hs_var, tp_var, dp_var = None, None, None
            
            for var_name in var_mapping['hs']:
                if var_name in ds_point:
                    hs = ds_point[var_name].values
                    hs_var = var_name
                    break
            for var_name in var_mapping['tp']:
                if var_name in ds_point:
                    tp = ds_point[var_name].values
                    tp_var = var_name
                    break
            for var_name in var_mapping['dp']:
                if var_name in ds_point:
                    dp = ds_point[var_name].values
                    dp_var = var_name
                    break
            
            if hs is None or tp is None or dp is None:
                available_vars = list(ds_point.data_vars)
                print(f"  ERROR: Could not find required variables.")
                print(f"  Available variables: {available_vars}")
                print(f"  Found: Hs={hs_var}, Tp={tp_var}, Dir={dp_var}")
                raise ValueError(f"Missing required wave variables in dataset")
            
            print(f"  Using variables: Hs={hs_var}, Tp={tp_var}, Dir={dp_var}")
            
            # Ensure arrays are 1D first
            hs = np.atleast_1d(hs).flatten()
            tp = np.atleast_1d(tp).flatten()
            dp = np.atleast_1d(dp).flatten()
            
            # Handle missing values
            hs = np.where(hs < 0, np.nan, hs)
            tp = np.where(tp < 0, np.nan, tp)
            dp = np.where(dp < 0, np.nan, dp)
            
            # Verify we have valid data
            if np.all(np.isnan(hs)) or np.all(np.isnan(tp)):
                print(f"  WARNING: All values are NaN after filtering")
            
            print(f"  Retrieved {len(hs)} timesteps: Hs={np.nanmean(hs):.2f}±{np.nanstd(hs):.2f}m, Tp={np.nanmean(tp):.1f}±{np.nanstd(tp):.1f}s")
            
            result = WaveConditions(
                time=ds_point['time'].values,
                hs=hs,
                tp=tp,
                dp=dp,
                longitude=float(ds_point[lon_name].values),
                latitude=float(ds_point[lat_name].values)
            )
            
            ds.close()
            return result
            
        except Exception as e:
            print(f"Error processing data: {e}")
            ds.close()
            return self._fetch_from_alternative(longitude, latitude, forecast_hours)
    
    def _fetch_from_alternative(
        self,
        longitude: float,
        latitude: float,
        forecast_hours: int
    ) -> WaveConditions:
        """
        Alternative fetch using synthetic data for testing.
        Generates realistic wave conditions for tropical Pacific.
        """
        warnings.warn("Using synthetic data - NOMADS unavailable. "
                     "For production use, ensure NOMADS access or provide local data.")
        
        n_times = forecast_hours // 3 + 1
        base_time = np.datetime64(datetime.utcnow().replace(minute=0, second=0, microsecond=0))
        times = np.array([base_time + np.timedelta64(3*i, 'h') for i in range(n_times)])
        
        # Generate realistic synthetic wave conditions for tropical Pacific
        # Based on typical trade wind conditions
        np.random.seed(int(longitude * latitude) % 1000)  # Reproducible but location-dependent
        
        # Tropical Pacific typical conditions: moderate trade wind waves
        hs_base = 1.8 + 0.4 * np.sin(np.linspace(0, 2*np.pi, n_times))  # 1.4-2.2m typical
        hs = hs_base + 0.3 * np.random.randn(n_times)
        hs = np.maximum(0.5, hs)  # Minimum 0.5m
        
        # Period typically 7-11s for trade wind waves
        tp = 9 + 1.5 * np.sin(np.linspace(0, np.pi, n_times)) + 0.8 * np.random.randn(n_times)
        tp = np.maximum(5, tp)
        
        # Direction: predominantly easterly trade winds (60-120 degrees)
        dp = 90 + 15 * np.sin(np.linspace(0, 2*np.pi, n_times)) + 10 * np.random.randn(n_times)
        dp = dp % 360
        
        print(f"  Generated synthetic data: Hs={hs.mean():.1f}±{hs.std():.1f}m, "
              f"Tp={tp.mean():.1f}±{tp.std():.1f}s")
        
        return WaveConditions(
            time=times,
            hs=hs,
            tp=tp,
            dp=dp,
            longitude=longitude,
            latitude=latitude
        )
    
    def fetch_forecast_spatial(
        self,
        lon_min: float,
        lon_max: float,
        lat_min: float,
        lat_max: float,
        forecast_hours: int = 48,
        historical_days: int = 0,
        variables: List[str] = None
    ) -> xr.Dataset:
        """
        Fetch WW3 forecast for a spatial bounding box.
        
        Parameters
        ----------
        lon_min, lon_max : float
            Longitude bounds in degrees
        lat_min, lat_max : float
            Latitude bounds in degrees
        forecast_hours : int
            Number of forecast hours into the future to retrieve (default: 48)
        historical_days : int
            Number of days in the past to retrieve (default: 0)
        variables : list
            Variables to fetch. Default: ['htsgwsfc', 'perpwsfc', 'dirpwsfc']
            
        Returns
        -------
        xr.Dataset
            Spatial wave conditions dataset
        """
        if variables is None:
            variables = ['htsgwsfc', 'perpwsfc', 'dirpwsfc']  # Hs, Tp, Dp
        
        # Try multiple URLs
        urls_to_try = self._get_all_possible_urls()
        
        for url in urls_to_try:
            try:
                print(f"Trying: {url}")
                ds = xr.open_dataset(url, engine='netcdf4', decode_timedelta=False)
                print(f"✓ Successfully connected to: {url}")
                break
            except Exception as e:
                print(f"✗ Failed: {str(e)[:100]}")
                continue
        else:
            print("All data sources failed.")
            return None
        
        try:
            # Normalize longitude to dataset convention
            if 'lon' in ds.dims:
                lon_name, lat_name = 'lon', 'lat'
            elif 'longitude' in ds.dims:
                lon_name, lat_name = 'longitude', 'latitude'
            else:
                lon_name, lat_name = 'longitude', 'latitude'
            
            ds_lon = ds[lon_name].values
            if ds_lon.max() > 180:
                # Dataset uses 0-360
                if lon_min < 0:
                    lon_min = lon_min + 360
                if lon_max < 0:
                    lon_max = lon_max + 360
            
            # Select spatial region and time range
            ds_times = ds['time'].values
            
            # Find current time in dataset
            now = np.datetime64('now', 'ns')
            time_diffs = np.abs(ds_times - now)
            now_idx = np.argmin(time_diffs)
            
            # Calculate start time: now - historical_days
            if len(ds_times) > 1:
                time_step_hours = (ds_times[1] - ds_times[0]) / np.timedelta64(1, 'h')
                historical_steps = int((historical_days * 24) / time_step_hours)
                start_idx = max(0, now_idx - historical_steps)
                
                total_hours = historical_days * 24 + forecast_hours
                n_times = min(int(total_hours / time_step_hours) + 1, len(ds_times) - start_idx)
            else:
                start_idx = 0
                n_times = 1
            
            start_time = ds_times[start_idx]
            end_time = ds_times[min(start_idx + n_times - 1, len(ds_times) - 1)]
            print(f"  Time range: {start_time} to {end_time}")
            print(f"  Spatial domain: lon=[{lon_min:.2f}, {lon_max:.2f}], lat=[{lat_min:.2f}, {lat_max:.2f}]")
            print(f"  Requesting {n_times} timesteps ({historical_days} days history + {forecast_hours/24:.1f} days forecast)")
            
            # Select spatial subset
            ds_spatial = ds.sel(
                {lon_name: slice(lon_min, lon_max),
                 lat_name: slice(lat_min, lat_max)}
            ).isel(time=slice(start_idx, start_idx + n_times))
            
            # Print spatial resolution
            lon_res = np.diff(ds_spatial[lon_name].values).mean() if len(ds_spatial[lon_name].values) > 1 else 0
            lat_res = np.diff(ds_spatial[lat_name].values).mean() if len(ds_spatial[lat_name].values) > 1 else 0
            print(f"  Resolution: {abs(lon_res):.3f}° lon × {abs(lat_res):.3f}° lat")
            print(f"  Grid size: {len(ds_spatial[lon_name])} × {len(ds_spatial[lat_name])} points")
            
            # Extract and rename variables
            var_mapping = {
                'hs': ['hs', 'Significant_height_of_combined_wind_waves_and_swell_surface', 
                       'Thgt', 'htsgwsfc', 'swh', 'significant_wave_height'],
                'tp': ['tp', 'Primary_wave_mean_period_surface', 'peak_period',
                       'Tper', 'perpwsfc', 'pp1d', 'peak_wave_period'],
                'dp': ['dir', 'Primary_wave_direction_surface', 'mean_wave_direction',
                       'Tdir', 'dirpwsfc', 'dp', 'peak_wave_direction']
            }
            
            # Find and rename variables
            result_ds = xr.Dataset()
            result_ds['time'] = ds_spatial['time']
            result_ds['lon'] = ds_spatial[lon_name]
            result_ds['lat'] = ds_spatial[lat_name]
            
            for target_name, possible_names in var_mapping.items():
                for var_name in possible_names:
                    if var_name in ds_spatial:
                        result_ds[target_name] = ds_spatial[var_name]
                        print(f"  Found {target_name} as '{var_name}'")
                        break
            
            ds.close()
            return result_ds
            
        except Exception as e:
            print(f"Error processing spatial data: {e}")
            ds.close()
            return None


# =============================================================================
# Transect Handling & Downscaling
# =============================================================================

class TransectDownscaler:
    """
    Downscales offshore wave conditions to coastal transects.
    
    Methods
    -------
    - direct : Direct application of offshore conditions (no transformation)
    - shoaling : Simple shoaling transformation (future)
    - refraction : Snell's law refraction (future)
    - lookup : Pre-computed lookup tables (future)
    """
    
    METHODS = ['direct', 'shoaling', 'refraction', 'lookup']
    
    def __init__(self, method: str = 'direct'):
        """
        Initialize downscaler.
        
        Parameters
        ----------
        method : str
            Downscaling method. Currently only 'direct' is implemented.
        """
        if method not in self.METHODS:
            raise ValueError(f"Method must be one of {self.METHODS}")
        self.method = method
        
    def load_transects(self, shapefile_path: str) -> List[Transect]:
        """
        Load transects from a shapefile.
        
        Expected attributes:
        - id or ID or transect_id : Transect identifier
        - orientation or azimuth : Shore-normal direction (optional)
        
        Parameters
        ----------
        shapefile_path : str
            Path to transect shapefile (points or lines)
            
        Returns
        -------
        list of Transect
            Loaded transects with coordinates
        """
        gdf = gpd.read_file(shapefile_path)
        
        # Get ID column
        id_col = None
        for col in ['id', 'ID', 'transect_id', 'TRANSECT_ID', 'name', 'NAME']:
            if col in gdf.columns:
                id_col = col
                break
        if id_col is None or gdf[id_col].isna().all():
            # Generate IDs if column missing or all values are NaN
            gdf['id'] = [f'T{i:04d}' for i in range(len(gdf))]
            id_col = 'id'
        elif gdf[id_col].isna().any():
            # Fill in missing IDs
            for idx in gdf[gdf[id_col].isna()].index:
                gdf.at[idx, id_col] = f'T{idx:04d}'
        
        # Get orientation column
        orient_col = None
        for col in ['orientation', 'azimuth', 'ORIENTATION', 'AZIMUTH', 'angle']:
            if col in gdf.columns:
                orient_col = col
                break
        
        transects = []
        for idx, row in gdf.iterrows():
            geom = row.geometry
            
            # Get centroid for point location
            if geom.geom_type == 'Point':
                lon, lat = geom.x, geom.y
            else:
                centroid = geom.centroid
                lon, lat = centroid.x, centroid.y
            
            # Get orientation
            if orient_col:
                orientation = row[orient_col]
            else:
                orientation = 270.0  # Default: waves from west
            
            transects.append(Transect(
                id=str(row[id_col]),
                longitude=lon,
                latitude=lat,
                orientation=orientation,
                geometry=geom
            ))
        
        print(f"Loaded {len(transects)} transects from {shapefile_path}")
        return transects
    
    def downscale(
        self,
        offshore_conditions: WaveConditions,
        transects: List[Transect]
    ) -> Dict[str, WaveConditions]:
        """
        Downscale offshore conditions to transects.
        
        Parameters
        ----------
        offshore_conditions : WaveConditions
            Offshore wave conditions time series
        transects : list of Transect
            Target transects
            
        Returns
        -------
        dict
            Dictionary mapping transect IDs to WaveConditions
        """
        if self.method == 'direct':
            return self._direct_downscale(offshore_conditions, transects)
        else:
            raise NotImplementedError(f"Method '{self.method}' not yet implemented")
    
    def _direct_downscale(
        self,
        offshore: WaveConditions,
        transects: List[Transect]
    ) -> Dict[str, WaveConditions]:
        """
        Direct application - no transformation.
        Simply assigns offshore conditions to each transect.
        """
        result = {}
        for t in transects:
            result[t.id] = WaveConditions(
                time=offshore.time.copy(),
                hs=offshore.hs.copy(),
                tp=offshore.tp.copy(),
                dp=offshore.dp.copy(),
                longitude=t.longitude,
                latitude=t.latitude
            )
        return result


# =============================================================================
# BEWARE2 Database Interface
# =============================================================================

class BEWARE2Database:
    """
    Interface to the BEWARE2 reef runup database.
    
    The BEWARE2 database contains pre-computed wave runup estimates (R2%)
    for 195 Representative Reef Profiles (RRPs) across a range of oceanic
    forcing conditions (Hs, Tp, WL).
    
    Reference: Pearson et al. (2017), NHESS
    """
    
    def __init__(self, nc_path: str):
        """
        Load BEWARE2 database.
        
        Parameters
        ----------
        nc_path : str
            Path to BEWARE2 NetCDF file
        """
        self.nc_path = Path(nc_path)
        if not self.nc_path.exists():
            raise FileNotFoundError(f"BEWARE2 database not found: {nc_path}")
        
        self.ds = xr.open_dataset(nc_path)
        self._load_metadata()
        self._build_interpolator()
        
    def _load_metadata(self):
        """Extract key metadata from database."""
        # Forcing conditions
        self.hs_values = self.ds['Hs'].values
        self.tp_values = self.ds['Tp'].values
        self.wl_values = self.ds['WL'].values
        
        # Get unique values for each parameter
        self.hs_unique = np.unique(self.hs_values)
        self.tp_unique = np.unique(self.tp_values)
        self.wl_unique = np.unique(self.wl_values)
        
        # Profile IDs
        rrp_chars = self.ds['RRPId'].values  # Shape: [nChars, nProfiles]
        self.rrp_ids = [''.join(rrp_chars[:, i].astype(str)).strip() 
                        for i in range(rrp_chars.shape[1])]
        self.n_profiles = len(self.rrp_ids)
        
        # R2 data shape
        self.r2_data = self.ds['R2data'].values  # [nR2estimates, nConditions, nProfiles]
        
        print(f"BEWARE2 database loaded:")
        print(f"  - {self.n_profiles} Representative Reef Profiles")
        print(f"  - {len(self.hs_values)} forcing conditions")
        print(f"  - Hs range: {self.hs_unique.min():.1f} - {self.hs_unique.max():.1f} m")
        print(f"  - Tp range: {self.tp_unique.min():.1f} - {self.tp_unique.max():.1f} s")
        print(f"  - WL range: {self.wl_unique.min():.1f} - {self.wl_unique.max():.1f} m")
    
    def _build_interpolator(self):
        """Build interpolator for R2 lookup."""
        # Create structured grid for interpolation
        # We'll interpolate mean R2 for each profile
        
        # Get mean R2 for each condition (averaging valid estimates)
        r2_mean = np.nanmean(self.r2_data, axis=0)  # [nConditions, nProfiles]
        
        # Build condition coordinate array
        self.condition_coords = np.column_stack([
            self.hs_values,
            self.tp_values,
            self.wl_values
        ])
        
        # Store for interpolation
        self._r2_mean = r2_mean
        self._r2_std = np.nanstd(self.r2_data, axis=0)
        
        # Build KD-tree for nearest neighbor fallback
        self._kdtree = cKDTree(self.condition_coords)
        
    def get_profile_ids(self) -> List[str]:
        """Return list of available RRP IDs."""
        return self.rrp_ids.copy()
    
    def query_runup(
        self,
        hs: np.ndarray,
        tp: np.ndarray,
        wl: np.ndarray,
        profile_idx: int = 0,
        method: str = 'linear'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Query R2% runup for given conditions.
        
        Parameters
        ----------
        hs : array-like
            Significant wave height [m]
        tp : array-like
            Peak wave period [s]
        wl : array-like
            Still water level [m above MSL]
        profile_idx : int
            Index of RRP to use (default: 0, first profile)
        method : str
            Interpolation method: 'linear' or 'nearest'
            
        Returns
        -------
        r2_mean : ndarray
            Interpolated mean R2% [m above SWL]
        r2_std : ndarray
            Interpolated R2% standard deviation [m]
        """
        hs = np.atleast_1d(hs)
        tp = np.atleast_1d(tp)
        wl = np.atleast_1d(wl)
        
        if not (len(hs) == len(tp) == len(wl)):
            raise ValueError("hs, tp, wl must have same length")
        
        n_points = len(hs)
        query_points = np.column_stack([hs, tp, wl])
        
        if method == 'nearest':
            # Nearest neighbor lookup
            _, indices = self._kdtree.query(query_points)
            r2_mean = self._r2_mean[indices, profile_idx]
            r2_std = self._r2_std[indices, profile_idx]
            
        elif method == 'linear':
            # Linear interpolation using barycentric on nearest neighbors
            r2_mean = np.zeros(n_points)
            r2_std = np.zeros(n_points)
            
            for i, qp in enumerate(query_points):
                r2_mean[i], r2_std[i] = self._interpolate_point(
                    qp, profile_idx
                )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return r2_mean, r2_std
    
    def _interpolate_point(
        self,
        query_point: np.ndarray,
        profile_idx: int,
        n_neighbors: int = 8
    ) -> Tuple[float, float]:
        """
        Interpolate R2 at a single point using inverse distance weighting.
        """
        # Find nearest neighbors
        distances, indices = self._kdtree.query(query_point, k=n_neighbors)
        
        # Handle exact match
        if distances[0] < 1e-10:
            return (self._r2_mean[indices[0], profile_idx],
                    self._r2_std[indices[0], profile_idx])
        
        # Inverse distance weighting
        weights = 1.0 / distances
        weights /= weights.sum()
        
        r2_mean = np.sum(weights * self._r2_mean[indices, profile_idx])
        r2_std = np.sum(weights * self._r2_std[indices, profile_idx])
        
        return r2_mean, r2_std
    
    def process_timeseries(
        self,
        wave_conditions: WaveConditions,
        water_level: np.ndarray,
        transect_id: str = "T0001",
        profile_idx: int = 0
    ) -> RunupResult:
        """
        Process full time series of wave conditions.
        
        Parameters
        ----------
        wave_conditions : WaveConditions
            Wave conditions time series
        water_level : ndarray
            Still water level time series [m above MSL]
        transect_id : str
            Transect identifier for output
        profile_idx : int
            RRP index to use
            
        Returns
        -------
        RunupResult
            Runup estimates for all timesteps
        """
        if len(water_level) != len(wave_conditions.time):
            raise ValueError("water_level must match wave_conditions time dimension")
        
        r2_mean, r2_std = self.query_runup(
            hs=wave_conditions.hs,
            tp=wave_conditions.tp,
            wl=water_level,
            profile_idx=profile_idx,
            method='linear'
        )
        
        return RunupResult(
            transect_id=transect_id,
            time=wave_conditions.time,
            r2_mean=r2_mean,
            r2_std=r2_std,
            hs_input=wave_conditions.hs,
            tp_input=wave_conditions.tp,
            wl_input=water_level,
            rrp_id=self.rrp_ids[profile_idx]
        )
    
    def close(self):
        """Close the dataset."""
        self.ds.close()


# =============================================================================
# Main Workflow Class
# =============================================================================

class WaveRunupForecaster:
    """
    Main workflow class combining WW3 fetching, downscaling, and BEWARE2 lookup.
    """
    
    def __init__(
        self,
        beware2_path: str,
        transect_shapefile: Optional[str] = None,
        downscale_method: str = 'direct'
    ):
        """
        Initialize the forecaster.
        
        Parameters
        ----------
        beware2_path : str
            Path to BEWARE2 NetCDF database
        transect_shapefile : str, optional
            Path to transect shapefile
        downscale_method : str
            Downscaling method (default: 'direct')
        """
        self.beware2 = BEWARE2Database(beware2_path)
        self.ww3_fetcher = WW3Fetcher()
        self.downscaler = TransectDownscaler(method=downscale_method)
        
        self.transects = []
        if transect_shapefile:
            self.transects = self.downscaler.load_transects(transect_shapefile)
    
    def add_transect(
        self,
        transect_id: str,
        longitude: float,
        latitude: float,
        orientation: float = 270.0
    ):
        """Add a transect manually."""
        self.transects.append(Transect(
            id=transect_id,
            longitude=longitude,
            latitude=latitude,
            orientation=orientation
        ))
    
    def run_forecast(
        self,
        offshore_lon: float,
        offshore_lat: float,
        water_level: float = 0.0,
        forecast_hours: int = 48,
        historical_days: int = 0,
        profile_idx: int = 0
    ) -> Dict[str, RunupResult]:
        """
        Run complete forecast workflow.
        
        Parameters
        ----------
        offshore_lon, offshore_lat : float
            Offshore point for WW3 extraction
        water_level : float or array
            Still water level [m above MSL]. Can be constant or time series.
        forecast_hours : int
            Forecast horizon in hours
        historical_days : int
            Number of days of historical data to retrieve (default: 0)
        profile_idx : int
            BEWARE2 profile index to use
            
        Returns
        -------
        dict
            Dictionary of RunupResult objects keyed by transect ID
        """
        if not self.transects:
            raise ValueError("No transects defined. Add transects first.")
        
        # Step 1: Fetch WW3 forecast
        print(f"\n{'='*60}")
        print("Step 1: Fetching WaveWatch III forecast")
        print(f"{'='*60}")
        offshore_waves = self.ww3_fetcher.fetch_forecast(
            longitude=offshore_lon,
            latitude=offshore_lat,
            forecast_hours=forecast_hours,
            historical_days=historical_days
        )
        print(f"  Retrieved {len(offshore_waves.time)} timesteps")
        print(f"  Hs range: {offshore_waves.hs.min():.2f} - {offshore_waves.hs.max():.2f} m")
        print(f"  Tp range: {offshore_waves.tp.min():.1f} - {offshore_waves.tp.max():.1f} s")
        
        # Step 2: Downscale to transects
        print(f"\n{'='*60}")
        print(f"Step 2: Downscaling to {len(self.transects)} transects")
        print(f"{'='*60}")
        transect_conditions = self.downscaler.downscale(offshore_waves, self.transects)
        
        # Step 3: Query BEWARE2 for each transect
        print(f"\n{'='*60}")
        print("Step 3: Computing wave runup from BEWARE2")
        print(f"{'='*60}")
        
        # Handle water level
        n_times = len(offshore_waves.time)
        if np.isscalar(water_level):
            wl_series = np.full(n_times, water_level)
        else:
            wl_series = np.asarray(water_level)
            if len(wl_series) != n_times:
                raise ValueError("water_level length must match forecast timesteps")
        
        results = {}
        for t_id, waves in transect_conditions.items():
            result = self.beware2.process_timeseries(
                wave_conditions=waves,
                water_level=wl_series,
                transect_id=t_id,
                profile_idx=profile_idx
            )
            results[t_id] = result
            print(f"  {t_id}: R2 range = {result.r2_mean.min():.2f} - {result.r2_mean.max():.2f} m")
        
        return results
    
    def to_dataframe(self, results: Dict[str, RunupResult]):
        """Convert results to pandas DataFrame."""
        import pandas as pd
        
        records = []
        for t_id, r in results.items():
            for i in range(len(r.time)):
                records.append({
                    'transect_id': t_id,
                    'time': r.time[i],
                    'r2_mean': float(np.atleast_1d(r.r2_mean[i])[0]),
                    'r2_std': float(np.atleast_1d(r.r2_std[i])[0]),
                    'hs': float(np.atleast_1d(r.hs_input[i])[0]),
                    'tp': float(np.atleast_1d(r.tp_input[i])[0]),
                    'wl': float(np.atleast_1d(r.wl_input[i])[0]),
                    'rrp_id': r.rrp_id
                })
        
        return pd.DataFrame(records)
    
    def close(self):
        """Clean up resources."""
        self.beware2.close()


# =============================================================================
# Tidal Prediction Functions
# =============================================================================

def predict_tide(
    times: np.ndarray,
    constituents: Dict[str, Dict[str, float]],
    reference_time: datetime = None
) -> np.ndarray:
    """
    Predict tidal elevation using harmonic constituents.
    
    Parameters
    ----------
    times : np.ndarray
        Array of datetime64 times for prediction
    constituents : dict
        Dictionary of tidal constituents with structure:
        {'M2': {'amplitude': 0.467, 'phase': 128.0, 'speed': 28.984104}, ...}
        - amplitude: in meters
        - phase: in degrees (Greenwich phase lag)
        - speed: in degrees per hour
    reference_time : datetime, optional
        Reference time for phase calculation (default: 2000-01-01 00:00:00 UTC)
    
    Returns
    -------
    np.ndarray
        Tidal elevation in meters above mean sea level
        
    Notes
    -----
    Tidal prediction formula:
    η(t) = Σ H_i * cos(ω_i * t - φ_i)
    
    where:
    - H_i = amplitude of constituent i
    - ω_i = angular speed of constituent i (degrees/hour)
    - φ_i = phase lag (degrees)
    - t = time since reference (hours)
    """
    if reference_time is None:
        reference_time = datetime(2000, 1, 1, 0, 0, 0)
    
    # Convert times to hours since reference
    ref_time_np = np.datetime64(reference_time)
    time_hours = (times - ref_time_np) / np.timedelta64(1, 'h')
    
    # Initialize tide elevation
    tide = np.zeros(len(times))
    
    # Sum contributions from all constituents
    for name, params in constituents.items():
        amplitude = params['amplitude']
        phase_deg = params['phase']
        speed_deg_per_hour = params['speed']
        
        # Skip constituents with zero amplitude
        if amplitude == 0.0:
            continue
        
        # Convert to radians
        phase_rad = np.radians(phase_deg)
        speed_rad_per_hour = np.radians(speed_deg_per_hour)
        
        # Calculate constituent contribution
        argument = speed_rad_per_hour * time_hours - phase_rad
        tide += amplitude * np.cos(argument)
    
    return tide


def get_kwajalein_constituents() -> Dict[str, Dict[str, float]]:
    """
    Get tidal constituents for Kwajalein Atoll.
    
    Returns
    -------
    dict
        Dictionary of tidal constituents with amplitude (m), phase (deg), and speed (deg/hour)
    """
    return {
        'M2':   {'amplitude': 0.467, 'phase': 128.0, 'speed': 28.984104},
        'S2':   {'amplitude': 0.262, 'phase': 148.6, 'speed': 30.0},
        'N2':   {'amplitude': 0.088, 'phase': 126.9, 'speed': 28.43973},
        'K1':   {'amplitude': 0.101, 'phase': 65.9,  'speed': 15.041069},
        'M4':   {'amplitude': 0.001, 'phase': 46.0,  'speed': 57.96821},
        'O1':   {'amplitude': 0.065, 'phase': 39.6,  'speed': 13.943035},
        'M6':   {'amplitude': 0.001, 'phase': 276.1, 'speed': 86.95232},
        'MK3':  {'amplitude': 0.0,   'phase': 0.0,   'speed': 44.025173},
        'S4':   {'amplitude': 0.0,   'phase': 0.0,   'speed': 60.0},
        'MN4':  {'amplitude': 0.0,   'phase': 0.0,   'speed': 57.423832},
        'NU2':  {'amplitude': 0.016, 'phase': 126.1, 'speed': 28.512583},
        'S6':   {'amplitude': 0.0,   'phase': 0.0,   'speed': 90.0},
        'MU2':  {'amplitude': 0.016, 'phase': 129.5, 'speed': 27.968208},
        '2N2':  {'amplitude': 0.012, 'phase': 119.0, 'speed': 27.895355},
        'OO1':  {'amplitude': 0.004, 'phase': 126.6, 'speed': 16.139101},
        'LAM2': {'amplitude': 0.004, 'phase': 122.3, 'speed': 29.455626},
        'S1':   {'amplitude': 0.005, 'phase': 249.8, 'speed': 15.0},
        'M1':   {'amplitude': 0.004, 'phase': 84.2,  'speed': 14.496694},
        'J1':   {'amplitude': 0.006, 'phase': 87.5,  'speed': 15.5854435},
        'MM':   {'amplitude': 0.008, 'phase': 15.7,  'speed': 0.5443747},
        'SSA':  {'amplitude': 0.0,   'phase': 0.0,   'speed': 0.0821373},
        'SA':   {'amplitude': 0.047, 'phase': 48.8,  'speed': 0.0410686},
        'MSF':  {'amplitude': 0.0,   'phase': 0.0,   'speed': 1.0158958},
        'MF':   {'amplitude': 0.011, 'phase': 16.5,  'speed': 1.0980331},
        'RHO':  {'amplitude': 0.003, 'phase': 29.2,  'speed': 13.471515},
        'Q1':   {'amplitude': 0.013, 'phase': 26.0,  'speed': 13.398661},
        'T2':   {'amplitude': 0.018, 'phase': 138.3, 'speed': 29.958933},
        'R2':   {'amplitude': 0.002, 'phase': 114.6, 'speed': 30.041067},
        '2Q1':  {'amplitude': 0.002, 'phase': 352.7, 'speed': 12.854286},
        'P1':   {'amplitude': 0.032, 'phase': 67.0,  'speed': 14.958931},
        '2SM2': {'amplitude': 0.001, 'phase': 9.7,   'speed': 31.015896},
        'M3':   {'amplitude': 0.002, 'phase': 320.4, 'speed': 43.47616},
        'L2':   {'amplitude': 0.015, 'phase': 125.0, 'speed': 29.528479},
        '2MK3': {'amplitude': 0.001, 'phase': 9.4,   'speed': 42.92714},
        'K2':   {'amplitude': 0.072, 'phase': 144.9, 'speed': 30.082138},
        'M8':   {'amplitude': 0.0,   'phase': 0.0,   'speed': 115.93642},
        'MS4':  {'amplitude': 0.001, 'phase': 129.1, 'speed': 58.984104},
    }


def get_guam_constituents() -> Dict[str, Dict[str, float]]:
    """
    Get tidal constituents for Guam.
    
    Returns
    -------
    dict
        Dictionary of tidal constituents with amplitude (m), phase (deg), and speed (deg/hour)
    """
    return {
        'M2':   {'amplitude': 0.22,  'phase': 291.4, 'speed': 28.984104},
        'S2':   {'amplitude': 0.056, 'phase': 306.7, 'speed': 30.0},
        'N2':   {'amplitude': 0.049, 'phase': 276.5, 'speed': 28.43973},
        'K1':   {'amplitude': 0.163, 'phase': 64.7,  'speed': 15.041069},
        'M4':   {'amplitude': 0.004, 'phase': 155.0, 'speed': 57.96821},
        'O1':   {'amplitude': 0.116, 'phase': 43.6,  'speed': 13.943035},
        'M6':   {'amplitude': 0.001, 'phase': 2.5,   'speed': 86.95232},
        'MK3':  {'amplitude': 0.001, 'phase': 132.5, 'speed': 44.025173},
        'S4':   {'amplitude': 0.001, 'phase': 227.9, 'speed': 60.0},
        'MN4':  {'amplitude': 0.001, 'phase': 138.5, 'speed': 57.423832},
        'NU2':  {'amplitude': 0.01,  'phase': 278.3, 'speed': 28.512583},
        'S6':   {'amplitude': 0.0,   'phase': 0.0,   'speed': 90.0},
        'MU2':  {'amplitude': 0.002, 'phase': 266.4, 'speed': 27.968208},
        '2N2':  {'amplitude': 0.007, 'phase': 245.2, 'speed': 27.895355},
        'OO1':  {'amplitude': 0.007, 'phase': 101.6, 'speed': 16.139101},
        'LAM2': {'amplitude': 0.002, 'phase': 328.7, 'speed': 29.455626},
        'S1':   {'amplitude': 0.005, 'phase': 236.1, 'speed': 15.0},
        'M1':   {'amplitude': 0.008, 'phase': 83.6,  'speed': 14.496694},
        'J1':   {'amplitude': 0.01,  'phase': 85.9,  'speed': 15.5854435},
        'MM':   {'amplitude': 0.008, 'phase': 355.5, 'speed': 0.5443747},
        'SSA':  {'amplitude': 0.0,   'phase': 0.0,   'speed': 0.0821373},
        'SA':   {'amplitude': 0.071, 'phase': 103.6, 'speed': 0.0410686},
        'MSF':  {'amplitude': 0.0,   'phase': 0.0,   'speed': 1.0158958},
        'MF':   {'amplitude': 0.01,  'phase': 18.0,  'speed': 1.0980331},
        'RHO':  {'amplitude': 0.005, 'phase': 36.1,  'speed': 13.471515},
        'Q1':   {'amplitude': 0.024, 'phase': 36.8,  'speed': 13.398661},
        'T2':   {'amplitude': 0.006, 'phase': 308.4, 'speed': 29.958933},
        'R2':   {'amplitude': 0.002, 'phase': 68.5,  'speed': 30.041067},
        '2Q1':  {'amplitude': 0.004, 'phase': 27.1,  'speed': 12.854286},
        'P1':   {'amplitude': 0.054, 'phase': 66.4,  'speed': 14.958931},
        '2SM2': {'amplitude': 0.001, 'phase': 278.4, 'speed': 31.015896},
        'M3':   {'amplitude': 0.001, 'phase': 334.4, 'speed': 43.47616},
        'L2':   {'amplitude': 0.007, 'phase': 319.5, 'speed': 29.528479},
        '2MK3': {'amplitude': 0.001, 'phase': 88.1,  'speed': 42.92714},
        'K2':   {'amplitude': 0.015, 'phase': 304.4, 'speed': 30.082138},
        'M8':   {'amplitude': 0.0,   'phase': 0.0,   'speed': 115.93642},
        'MS4':  {'amplitude': 0.004, 'phase': 212.4, 'speed': 58.984104},
    }


# =============================================================================
# Convenience Functions
# =============================================================================

def create_sample_transects_shapefile(output_path: str, locations: List[dict]):
    """
    Create a sample transects shapefile.
    
    Parameters
    ----------
    output_path : str
        Output shapefile path
    locations : list of dict
        Each dict should have: 'id', 'lon', 'lat', 'orientation' (optional)
    """
    from shapely.geometry import Point
    
    records = []
    for loc in locations:
        records.append({
            'id': loc.get('id', 'T0001'),
            'orientation': loc.get('orientation', 270.0),
            'geometry': Point(loc['lon'], loc['lat'])
        })
    
    gdf = gpd.GeoDataFrame(records, crs='EPSG:4326')
    gdf.to_file(output_path)
    print(f"Created transects shapefile: {output_path}")


def create_sample_beware2_database(output_path: str):
    """
    Create a minimal sample BEWARE2-like database for testing.
    
    This creates a simplified version with synthetic data.
    """
    # Define forcing conditions grid
    hs_vals = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0])
    tp_vals = np.array([6, 8, 10, 12, 14, 16])
    wl_vals = np.array([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    
    # Create all combinations
    hs_grid, tp_grid, wl_grid = np.meshgrid(hs_vals, tp_vals, wl_vals, indexing='ij')
    hs_flat = hs_grid.ravel()
    tp_flat = tp_grid.ravel()
    wl_flat = wl_grid.ravel()
    n_conditions = len(hs_flat)
    
    # Create synthetic profiles (3 profiles for testing)
    n_profiles = 3
    rrp_ids = np.array([list(f'P{i:02d}') for i in range(n_profiles)]).T
    
    # Cross-shore positions
    cross_shore = np.linspace(-100, 500, 200)
    n_cs = len(cross_shore)
    
    # Synthetic profile elevations (reef-like)
    elevations = np.zeros((n_cs, n_profiles))
    for p in range(n_profiles):
        reef_depth = -5 - p * 2  # Varying reef depths
        beach_slope = 0.08 + p * 0.02
        x_transition = 100 + p * 50
        
        for i, x in enumerate(cross_shore):
            if x < 0:
                elevations[i, p] = reef_depth
            elif x < x_transition:
                elevations[i, p] = reef_depth + (x / x_transition) * (-reef_depth)
            else:
                elevations[i, p] = (x - x_transition) * beach_slope
    
    # Synthetic R2 data using simplified runup formula
    # R2 ~ 1.1 * sqrt(Hs * L0) * sqrt(beach_slope) + WL contribution
    n_estimates = 5
    r2_data = np.zeros((n_estimates, n_conditions, n_profiles))
    
    for p in range(n_profiles):
        beach_slope = 0.08 + p * 0.02
        for c in range(n_conditions):
            hs = hs_flat[c]
            tp = tp_flat[c]
            wl = wl_flat[c]
            
            L0 = 1.56 * tp**2  # Deep water wavelength
            # Simplified runup (loosely based on Stockdon et al.)
            r2_base = 0.3 * np.sqrt(hs * L0) * np.sqrt(beach_slope)
            
            # Add some variability for multiple estimates
            for e in range(n_estimates):
                r2_data[e, c, p] = r2_base * (0.9 + 0.2 * np.random.rand())
    
    # Handle missing values
    r2_data = np.where(r2_data < 0, -999.0, r2_data)
    
    # Create xarray dataset
    ds = xr.Dataset(
        {
            'CrossShorePosition': (['nCrossShorePoints'], cross_shore),
            'RRPId': (['nCharactersID', 'nProfiles'], rrp_ids),
            'RRPElevation': (['nCrossShorePoints', 'nProfiles'], elevations),
            'Hs': (['nConditions'], hs_flat),
            'Tp': (['nConditions'], tp_flat),
            'WL': (['nConditions'], wl_flat),
            'CfMod': (['nCfvariation'], np.array([0.03, 0.08])),
            'BsMod': (['nBsvariation'], np.array([0.06, 0.14])),
            'R2data': (['nR2estimates', 'nConditions', 'nProfiles'], r2_data),
            'R2CfMod': (['nCfvariation', 'nConditions', 'nProfiles'], 
                        np.ones((2, n_conditions, n_profiles))),
            'R2BsMod': (['nBsvariation', 'nConditions', 'nProfiles'], 
                        np.ones((2, n_conditions, n_profiles))),
        },
        attrs={
            'title': 'Sample BEWARE2-like database for testing',
            'created': str(datetime.now()),
        }
    )
    
    # Add variable attributes
    ds['CrossShorePosition'].attrs = {
        'description': 'Cross-shore position of RRP elevation profiles',
        'units': 'm'
    }
    ds['Hs'].attrs = {'description': 'Offshore significant wave height', 'units': 'm'}
    ds['Tp'].attrs = {'description': 'Offshore peak wave period', 'units': 's'}
    ds['WL'].attrs = {'description': 'Still water level above MSL', 'units': 'm + MSL'}
    ds['R2data'].attrs = {
        'description': 'R2% wave runup estimates',
        'units': 'm',
        '_FillValue': -999.0
    }
    
    ds.to_netcdf(output_path)
    print(f"Created sample BEWARE2 database: {output_path}")
    return ds


# =============================================================================
# Visualization and Output Functions
# =============================================================================

def create_transect_visualizations(
    df: pd.DataFrame,
    spatial_data: 'xr.Dataset',
    snapwave_data: 'xr.Dataset',
    transects: List,
    output_dir: Path,
    water_level: float = 0.5
):
    """Create individual forecast plots for each transect.
    
    Parameters
    ----------
    df : pd.DataFrame
        Runup forecast results
    spatial_data : xr.Dataset
        WW3 spatial forecast (offshore)
    snapwave_data : xr.Dataset
        SnapWave downscaled forecast (nearshore), optional
    transects : list
        List of Transect objects
    output_dir : Path
        Output directory
    water_level : float
        Water level used in forecast [m above MSL]
    """
    import matplotlib.pyplot as plt
    
    print("\n" + "="*70)
    print("CREATING INDIVIDUAL TRANSECT VISUALIZATIONS")
    print("="*70)
    
    transect_ids = df['transect_id'].unique()
    n_transects = len(transect_ids)
    print(f"  Generating plots for {n_transects} transects...")
    
    # Extract offshore WW3 data for each transect location
    ww3_transect_data = {}
    if spatial_data is not None:
        for transect in transects:
            lon_idx = np.argmin(np.abs(spatial_data['lon'].values - transect.longitude))
            lat_idx = np.argmin(np.abs(spatial_data['lat'].values - transect.latitude))
            
            hs_ts = spatial_data['hs'].isel(lon=lon_idx, lat=lat_idx).values.flatten()
            tp_ts = spatial_data['tp'].isel(lon=lon_idx, lat=lat_idx).values.flatten()
            times = spatial_data['time'].values
            
            ww3_transect_data[transect.id] = {
                'time': times,
                'hs': hs_ts,
                'tp': tp_ts
            }
    
    # Extract SnapWave downscaled data at transect locations
    snapwave_transect_data = {}
    if snapwave_data is not None:
        try:
            # Find SnapWave variable names
            hs_var = None
            if 'hm0' in snapwave_data.variables:
                hs_var = 'hm0'
            elif 'Hm0' in snapwave_data.variables:
                hs_var = 'Hm0'
            elif 'hs' in snapwave_data.variables:
                hs_var = 'hs'
            
            tp_var = None
            if 'tp' in snapwave_data.variables:
                tp_var = 'tp'
            elif 'Tm01' in snapwave_data.variables:
                tp_var = 'Tm01'
            
            if hs_var and 'mesh2d_node_x' in snapwave_data.variables:
                x_coords = snapwave_data['mesh2d_node_x'].values
                y_coords = snapwave_data['mesh2d_node_y'].values
                times_snap = snapwave_data['time'].values
                
                for transect in transects:
                    distances = np.sqrt((x_coords - transect.longitude)**2 + 
                                       (y_coords - transect.latitude)**2)
                    nearest_idx = np.argmin(distances)
                    
                    hs_ts = snapwave_data[hs_var].isel(nmesh2d_node=nearest_idx).values
                    tp_ts = snapwave_data[tp_var].isel(nmesh2d_node=nearest_idx).values if tp_var else None
                    
                    snapwave_transect_data[transect.id] = {
                        'time': times_snap,
                        'hs': hs_ts,
                        'tp': tp_ts
                    }
        except Exception as e:
            print(f"  WARNING: Could not extract SnapWave data: {e}")
    
    # Create individual plots for each transect
    for t_id in transect_ids:
        transect_dir = output_dir / t_id
        transect_dir.mkdir(exist_ok=True)
        
        # Filter data for this transect
        transect_df = df[df['transect_id'] == t_id].copy()
        times = pd.to_datetime(transect_df['time'])
        
        # Create figure with 3 subplots
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        
        # Panel 1: Wave Height
        ax1 = axes[0]
        if t_id in ww3_transect_data:
            ww3_times = pd.to_datetime(ww3_transect_data[t_id]['time'])
            ax1.plot(ww3_times, ww3_transect_data[t_id]['hs'],
                    'b-', linewidth=2, label='WW3 Offshore', marker='o', markersize=4)
        
        if t_id in snapwave_transect_data:
            snap_times = pd.to_datetime(snapwave_transect_data[t_id]['time'])
            ax1.plot(snap_times, snapwave_transect_data[t_id]['hs'],
                    'r-', linewidth=2, label='SnapWave Nearshore', marker='s', markersize=4)
        
        ax1.set_ylabel('Hs [m]', fontsize=11, fontweight='bold')
        ax1.set_title(f'Transect {t_id} - Wave Forecast', fontsize=13, fontweight='bold')
        ax1.legend(loc='best', fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # Panel 2: Wave Period
        ax2 = axes[1]
        if t_id in ww3_transect_data:
            ax2.plot(ww3_times, ww3_transect_data[t_id]['tp'],
                    'b-', linewidth=2, label='WW3 Offshore', marker='o', markersize=4)
        
        if t_id in snapwave_transect_data and snapwave_transect_data[t_id]['tp'] is not None:
            snap_times = pd.to_datetime(snapwave_transect_data[t_id]['time'])
            ax2.plot(snap_times, snapwave_transect_data[t_id]['tp'],
                    'r-', linewidth=2, label='SnapWave Nearshore', marker='s', markersize=4)
        
        ax2.set_ylabel('Tp [s]', fontsize=11, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # Panel 3: Total Water Level
        ax3 = axes[2]
        swl_values = transect_df['wl'].values
        r2_mean = transect_df['r2_mean'].values
        r2_std = transect_df['r2_std'].values
        
        twl_mean = swl_values + r2_mean
        twl_upper = swl_values + r2_mean + r2_std
        twl_lower = swl_values + r2_mean - r2_std
        
        ax3.fill_between(times, twl_lower, twl_upper,
                        alpha=0.3, color='purple', label='TWL ±1 Std Dev')
        ax3.plot(times, twl_mean, color='purple', linewidth=2.5, 
                label='TWL (SWL + R2%)', marker='o', markersize=5)
        ax3.plot(times, swl_values, 'g--', linewidth=2, 
                label='SWL (Tide)', marker='s', markersize=4, alpha=0.7)
        ax3.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=1, label='MSL')
        
        ax3.set_ylabel('Water Level\n[m above MSL]', fontsize=11, fontweight='bold')
        ax3.set_xlabel('Time', fontsize=11, fontweight='bold')
        ax3.legend(loc='best', fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # Add info box
        transect_obj = next(t for t in transects if t.id == t_id)
        info_text = (f"Location: {transect_obj.longitude:.4f}°E, {transect_obj.latitude:.4f}°N\n"
                    f"Forecast Period: {times.min().strftime('%Y-%m-%d %H:%M')} to "
                    f"{times.max().strftime('%Y-%m-%d %H:%M')}\n"
                    f"TWL Range: {twl_mean.min():.2f} - {twl_mean.max():.2f} m")
        
        fig.text(0.99, 0.01, info_text, ha='right', va='bottom', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        
        # Save figure
        fig_path = transect_dir / f"{t_id}_forecast.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"  All {n_transects} transect plots saved to individual folders")


def create_spatial_plots(
    spatial_data: 'xr.Dataset',
    transects: List,
    output_dir: Path,
    time_step_hours: int = 6,
    subfolder: str = "spatial_forecast"
):
    """Create spatial plots of wave forecast - one figure per timestamp.
    
    Parameters
    ----------
    spatial_data : xr.Dataset
        Spatial wave forecast data
    transects : list
        List of Transect objects
    output_dir : Path
        Output directory
    time_step_hours : int
        Create plot every N hours (default: 6)
    subfolder : str
        Subfolder name for output (default: "spatial_forecast")
    """
    import matplotlib.pyplot as plt
    
    if spatial_data is None:
        print("No spatial data available for plotting.")
        return None
    
    print(f"\n  Creating spatial forecast plots (every {time_step_hours} hours)...")
    
    # Create subdirectory
    spatial_dir = output_dir / subfolder
    spatial_dir.mkdir(exist_ok=True)
    
    # Select timestamps
    n_times = len(spatial_data['time'])
    time_indices = np.arange(0, n_times, time_step_hours)
    
    # Use fixed color scale for all plots
    hs_vmin = 0.0
    hs_vmax = 5.0
    print(f'  Using fixed color scale: Hs range [{hs_vmin:.2f}, {hs_vmax:.2f}] m')
    
    # Extract transect coordinates
    transect_lons = [t.longitude for t in transects]
    transect_lats = [t.latitude for t in transects]
    
    print(f"  Generating {len(time_indices)} spatial forecast maps...")
    
    fig_paths = []
    
    for idx, time_idx in enumerate(time_indices):
        fig, ax = plt.subplots(figsize=(10, 8))
        
        time_val = spatial_data['time'].values[time_idx]
        time_str = str(time_val)[:19].replace('T', ' ')
        time_filename = str(time_val)[:16].replace('T', '_').replace(':', '')
        
        # Plot wave height
        hs_data = spatial_data['hs'].isel(time=time_idx).squeeze()
        lon_vals = spatial_data['lon'].values
        lat_vals = spatial_data['lat'].values
        lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)
        
        im = ax.pcolormesh(lon_grid, lat_grid, hs_data.values, 
                          shading='auto', cmap='viridis', vmin=hs_vmin, vmax=hs_vmax)
        
        # Add transect locations
        ax.plot(transect_lons, transect_lats, 'r^', markersize=10, 
                markeredgecolor='white', markeredgewidth=1.5, label='Transects')
        
        # Add wave direction arrow
        if 'dp' in spatial_data.variables:
            dp_data = spatial_data['dp'].isel(time=time_idx)
            mean_direction = float(np.nanmean(dp_data.values))
            
            arrow_x, arrow_y = 0.08, 0.92
            angle_going_to = mean_direction + 180
            math_angle = 90 - angle_going_to
            angle_rad = np.radians(math_angle)
            arrow_length = 0.08
            dx = arrow_length * np.cos(angle_rad)
            dy = arrow_length * np.sin(angle_rad)
            
            ax.annotate('', xy=(arrow_x + dx, arrow_y + dy), xytext=(arrow_x, arrow_y),
                       xycoords='axes fraction',
                       arrowprops=dict(arrowstyle='->', lw=3, 
                                     facecolor='white', edgecolor='black'))
            ax.text(arrow_x, arrow_y - 0.05, f'{mean_direction:.0f}°', 
                   transform=ax.transAxes, fontsize=10, fontweight='bold',
                   ha='center', va='top', color='white',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        
        cbar = plt.colorbar(im, ax=ax, orientation='vertical', pad=0.02)
        cbar.set_label('Significant Wave Height [m]', fontsize=11)
        
        ax.set_xlabel('Longitude [°E]', fontsize=11)
        ax.set_ylabel('Latitude [°N]', fontsize=11)
        ax.set_title(f'Wave Height Forecast\n{time_str}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper right', fontsize=10)
        
        ax.text(0.02, 0.02, f'Timestep {idx+1}/{len(time_indices)}', 
               transform=ax.transAxes, fontsize=9, 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        fig_path = spatial_dir / f"forecast_{time_filename}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        fig_paths.append(fig_path)
        
        if (idx + 1) % 10 == 0:
            print(f"    Completed {idx + 1}/{len(time_indices)} figures")
    
    print(f"  All {len(fig_paths)} spatial forecast figures saved to: {spatial_dir}")
    
    return spatial_dir


def create_comparison_plots(
    spatial_data: 'xr.Dataset',
    snapwave_data: 'xr.Dataset',
    transects: List,
    output_dir: Path,
    n_snapshots: int = 12,
    subfolder: str = "comparison_forecast",
    zoom_box: tuple = None
):
    """Create comparison plots of WW3 (offshore) vs SnapWave (nearshore).
    
    Parameters
    ----------
    spatial_data : xr.Dataset
        WW3 spatial forecast data
    snapwave_data : xr.Dataset
        SnapWave downscaled data
    transects : list
        List of Transect objects
    output_dir : Path
        Output directory
    n_snapshots : int
        Number of time snapshots to plot
    subfolder : str
        Subfolder name for output
    zoom_box : tuple, optional
        Zoom region as (lon_min, lon_max, lat_min, lat_max). If provided, creates
        additional zoomed-in plots for each timestep.
    """
    import matplotlib.pyplot as plt
    
    if spatial_data is None or snapwave_data is None:
        print("Missing data for comparison plots.")
        return None
    
    print(f"\n  Creating comparison plots ({n_snapshots} snapshots)...")

    comparison_dir = output_dir / subfolder
    comparison_dir.mkdir(exist_ok=True)

    # Use SnapWave times as the reference (these are the coarsened timesteps)
    n_snap_times = len(snapwave_data['time'])
    time_indices = np.linspace(0, n_snap_times-1, min(n_snapshots, n_snap_times), dtype=int)

    transect_lons = [t.longitude for t in transects]
    transect_lats = [t.latitude for t in transects]

    # Determine plot extent from SnapWave grid
    snap_lon_min = snapwave_data['mesh2d_node_x'].values.min()
    snap_lon_max = snapwave_data['mesh2d_node_x'].values.max()
    snap_lat_min = snapwave_data['mesh2d_node_y'].values.min()
    snap_lat_max = snapwave_data['mesh2d_node_y'].values.max()
    
    # Add small buffer
    buffer = 0.02
    extent = [snap_lon_min - buffer, snap_lon_max + buffer,
              snap_lat_min - buffer, snap_lat_max + buffer]
    
    
    # Use fixed color scale for all plots
    hs_vmin = 0.0
    hs_vmax = 3.0
    hs_levels = np.arange(hs_vmin, hs_vmax + 0.5, 0.5)  # 0, 0.5, 1.0, ..., 5.0
    
    print(f'  Using fixed color scale: Hs range [{hs_vmin:.2f}, {hs_vmax:.2f}] m in {len(hs_levels)} levels')
    
    fig_paths = []
    
    for idx, snap_time_idx in enumerate(time_indices):
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))

        # Get the actual timestamp from SnapWave data
        time_val = snapwave_data['time'].values[snap_time_idx]
        time_str = str(time_val)[:19].replace('T', ' ')
        time_filename = str(time_val)[:16].replace('T', '_').replace(':', '')

        # Find corresponding WW3 time index (nearest match)
        ww3_times = spatial_data['time'].values
        ww3_time_idx = np.argmin(np.abs(ww3_times - time_val))

        # Panel A: WW3
        ax1 = axes[0]
        hs_ww3 = spatial_data['hs'].isel(time=ww3_time_idx).squeeze()
        lon_vals = spatial_data['lon'].values
        lat_vals = spatial_data['lat'].values
        lon_grid, lat_grid = np.meshgrid(lon_vals, lat_vals)

        im1 = ax1.pcolormesh(lon_grid, lat_grid, hs_ww3.values,
                            shading='auto', cmap='viridis', vmin=hs_vmin, vmax=hs_vmax)
        ax1.plot(transect_lons, transect_lats, 'r^', markersize=8,
                markeredgecolor='white', markeredgewidth=1.5, label='Transects')
        
        # Add WW3 direction arrow
        if 'dp' in spatial_data.variables:
            dp_ww3 = spatial_data['dp'].isel(time=ww3_time_idx).squeeze()
            mean_dir_ww3 = float(np.nanmean(dp_ww3.values))
            arrow_x, arrow_y = 0.08, 0.92
            angle_going_to = mean_dir_ww3 + 180
            math_angle = 90 - angle_going_to
            angle_rad = np.radians(math_angle)
            arrow_length = 0.08
            dx = arrow_length * np.cos(angle_rad)
            dy = arrow_length * np.sin(angle_rad)
            
            ax1.annotate('', xy=(arrow_x + dx, arrow_y + dy), xytext=(arrow_x, arrow_y),
                        xycoords='axes fraction',
                        arrowprops=dict(arrowstyle='->', lw=3, color='white',
                                      edgecolor='black', linewidth=0.5))
            ax1.text(arrow_x, arrow_y - 0.05, f'{mean_dir_ww3:.0f}°', 
                    transform=ax1.transAxes, fontsize=10, fontweight='bold',
                    ha='center', va='top', color='white',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
        
        ax1.set_xlabel('Longitude [°E]', fontsize=11)
        ax1.set_ylabel('Latitude [°N]', fontsize=11)
        ax1.set_title('A) WW3 Offshore Forecast', fontsize=12, fontweight='bold')
        ax1.set_xlim(extent[0], extent[1])
        ax1.set_ylim(extent[2], extent[3])
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.legend(loc='upper right', fontsize=9)
        
        # Panel B: SnapWave
        ax2 = axes[1]
        hs_snap = None
        if 'hm0' in snapwave_data.variables:
            hs_snap = snapwave_data['hm0'].isel(time=snap_time_idx).values
        elif 'Hm0' in snapwave_data.variables:
            hs_snap = snapwave_data['Hm0'].isel(time=snap_time_idx).values
        elif 'hs' in snapwave_data.variables:
            hs_snap = snapwave_data['hs'].isel(time=snap_time_idx).values
        
        if hs_snap is not None and 'mesh2d_node_x' in snapwave_data.variables:
            from matplotlib.tri import Triangulation
            
            x_coords = snapwave_data['mesh2d_node_x'].values
            y_coords = snapwave_data['mesh2d_node_y'].values
            
            # Mask invalid values (NaN, inf) in hs_snap
            valid_mask = np.isfinite(hs_snap)
            if not np.any(valid_mask):
                print('    WARNING: All SnapWave Hs values are invalid (NaN/inf)')
                hs_snap = None
            elif not np.all(valid_mask):
                # Replace invalid values with nearest valid value
                hs_snap = np.nan_to_num(hs_snap, nan=0.0, posinf=hs_vmax, neginf=0.0)
                print(f'    Masked {(~valid_mask).sum()} invalid values in SnapWave data')
            
            # Check if mesh connectivity is available (UGRID standard)
            if 'mesh2d_face_nodes' in snapwave_data.variables:
                # Read UGRID connectivity and convert to triangles
                face_nodes = snapwave_data['mesh2d_face_nodes'].values
                
                # Handle NaN/fill values and convert to int
                face_nodes = np.nan_to_num(face_nodes, nan=-1).astype(int)
                
                # UGRID uses 0-based or 1-based indexing, check and adjust
                valid_indices = face_nodes[face_nodes >= 0]
                if len(valid_indices) > 0 and valid_indices.min() == 1:
                    face_nodes = face_nodes - 1  # Convert to 0-based
                
                # Build triangles from faces (handle quads by splitting into triangles)
                triangles = []
                for face in face_nodes:
                    # Filter valid nodes
                    valid = face[(face >= 0) & (face < len(x_coords))]
                    if len(valid) == 3:
                        triangles.append(valid)
                    elif len(valid) == 4:
                        # Split quad into 2 triangles
                        triangles.append([valid[0], valid[1], valid[2]])
                        triangles.append([valid[0], valid[2], valid[3]])
                    elif len(valid) > 4:
                        # Fan triangulation for polygons
                        for i in range(1, len(valid) - 1):
                            triangles.append([valid[0], valid[i], valid[i+1]])
                
                if len(triangles) > 0:
                    triangles = np.array(triangles)
                    triang = Triangulation(x_coords, y_coords, triangles)
                    sc = ax2.tricontourf(triang, hs_snap, levels=hs_levels, 
                                        cmap='viridis', vmin=hs_vmin, vmax=hs_vmax, extend='max')
                else:
                    # Fallback: auto-triangulation
                    sc = ax2.tricontourf(x_coords, y_coords, hs_snap, levels=hs_levels,
                                        cmap='viridis', vmin=hs_vmin, vmax=hs_vmax, extend='max')
            else:
                # Auto-triangulation without connectivity
                sc = ax2.tricontourf(x_coords, y_coords, hs_snap, levels=hs_levels,
                                    cmap='viridis', vmin=hs_vmin, vmax=hs_vmax, extend='max')
            
            # Add SnapWave direction arrow
            if 'wd' in snapwave_data.variables:
                wd_snap = snapwave_data['wd'].isel(time=snap_time_idx).values
                mean_dir_snap = float(np.nanmean(wd_snap))
                arrow_x, arrow_y = 0.08, 0.92
                angle_going_to = mean_dir_snap + 180
                math_angle = 90 - angle_going_to
                angle_rad = np.radians(math_angle)
                arrow_length = 0.08
                dx = arrow_length * np.cos(angle_rad)
                dy = arrow_length * np.sin(angle_rad)
                
                ax2.annotate('', xy=(arrow_x + dx, arrow_y + dy), xytext=(arrow_x, arrow_y),
                            xycoords='axes fraction',
                            arrowprops=dict(arrowstyle='->', lw=3, color='white',
                                          edgecolor='black', linewidth=0.5))
                ax2.text(arrow_x, arrow_y - 0.05, f'{mean_dir_snap:.0f}°', 
                        transform=ax2.transAxes, fontsize=10, fontweight='bold',
                        ha='center', va='top', color='white',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7))
            
            # Add shared colorbar for both panels - positioned outside the plots
            cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])  # [left, bottom, width, height]
            cbar = fig.colorbar(sc, cax=cbar_ax, orientation='vertical')
            cbar.set_label('Hs [m]', fontsize=11, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, 'SnapWave data\nnot available',
                    ha='center', va='center', transform=ax2.transAxes,
                    fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat'))
        
        ax2.plot(transect_lons, transect_lats, 'r^', markersize=8,
                markeredgecolor='white', markeredgewidth=1.5, label='Transects')
        ax2.set_xlabel('Longitude [°E]', fontsize=11)
        ax2.set_ylabel('Latitude [°N]', fontsize=11)
        ax2.set_title('B) SnapWave Nearshore Downscaled', fontsize=12, fontweight='bold')
        ax2.set_xlim(extent[0], extent[1])
        ax2.set_ylim(extent[2], extent[3])
        ax2.grid(True, alpha=0.3, linestyle='--')
        ax2.legend(loc='upper right', fontsize=9)
        
        fig.suptitle(f'Wave Height Forecast: WW3 Offshore vs SnapWave Downscaled - {time_str}',
                    fontsize=14, fontweight='bold', y=0.98)

        plt.tight_layout(rect=[0, 0, 0.90, 0.96])  # Leave space on right for colorbar

        fig_path = comparison_dir / f"comparison_{time_filename}.png"
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()

        fig_paths.append(fig_path)
        
        # Create zoomed plot if zoom_box is provided
        if zoom_box is not None:
            zoom_lon_min, zoom_lon_max, zoom_lat_min, zoom_lat_max = zoom_box
            zoom_extent = [zoom_lon_min, zoom_lon_max, zoom_lat_min, zoom_lat_max]
            
            fig_zoom, axes_zoom = plt.subplots(1, 2, figsize=(18, 8))
            
            # Panel A: WW3 (zoomed)
            ax1z = axes_zoom[0]
            im1z = ax1z.pcolormesh(lon_grid, lat_grid, hs_ww3.values,
                                shading='auto', cmap='viridis', vmin=hs_vmin, vmax=hs_vmax)
            ax1z.plot(transect_lons, transect_lats, 'r^', markersize=10,
                    markeredgecolor='white', markeredgewidth=1.5, label='Transects')
            
            # Add transect labels for zoomed view
            for t in transects:
                if zoom_lon_min <= t.longitude <= zoom_lon_max and zoom_lat_min <= t.latitude <= zoom_lat_max:
                    ax1z.annotate(t.id, (t.longitude, t.latitude), 
                                xytext=(5, 5), textcoords='offset points',
                                fontsize=8, color='white', fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.7))
            
            ax1z.set_xlabel('Longitude [°E]', fontsize=11)
            ax1z.set_ylabel('Latitude [°N]', fontsize=11)
            ax1z.set_title('A) WW3 Offshore Forecast (Zoomed)', fontsize=12, fontweight='bold')
            ax1z.set_xlim(zoom_extent[0], zoom_extent[1])
            ax1z.set_ylim(zoom_extent[2], zoom_extent[3])
            ax1z.grid(True, alpha=0.3, linestyle='--')
            ax1z.legend(loc='upper right', fontsize=9)
            
            # Panel B: SnapWave (zoomed)
            ax2z = axes_zoom[1]
            if hs_snap is not None and 'mesh2d_node_x' in snapwave_data.variables:
                # Re-use same triangulation from main plot
                if 'mesh2d_face_nodes' in snapwave_data.variables:
                    face_nodes = snapwave_data['mesh2d_face_nodes'].values
                    face_nodes = np.nan_to_num(face_nodes, nan=-1).astype(int)
                    valid_indices = face_nodes[face_nodes >= 0]
                    if len(valid_indices) > 0 and valid_indices.min() == 1:
                        face_nodes = face_nodes - 1
                    triangles = []
                    for face in face_nodes:
                        valid = face[(face >= 0) & (face < len(x_coords))]
                        if len(valid) == 3:
                            triangles.append(valid)
                        elif len(valid) == 4:
                            triangles.append([valid[0], valid[1], valid[2]])
                            triangles.append([valid[0], valid[2], valid[3]])
                        elif len(valid) > 4:
                            for i in range(1, len(valid) - 1):
                                triangles.append([valid[0], valid[i], valid[i+1]])
                    if len(triangles) > 0:
                        triangles = np.array(triangles)
                        triang_z = Triangulation(x_coords, y_coords, triangles)
                        sc_z = ax2z.tricontourf(triang_z, hs_snap, levels=hs_levels, 
                                            cmap='viridis', vmin=hs_vmin, vmax=hs_vmax, extend='max')
                    else:
                        sc_z = ax2z.tricontourf(x_coords, y_coords, hs_snap, levels=hs_levels,
                                            cmap='viridis', vmin=hs_vmin, vmax=hs_vmax, extend='max')
                else:
                    sc_z = ax2z.tricontourf(x_coords, y_coords, hs_snap, levels=hs_levels,
                                        cmap='viridis', vmin=hs_vmin, vmax=hs_vmax, extend='max')
                
                # Add colorbar for zoomed plot
                cbar_ax_z = fig_zoom.add_axes([0.92, 0.15, 0.02, 0.7])
                cbar_z = fig_zoom.colorbar(sc_z, cax=cbar_ax_z, orientation='vertical')
                cbar_z.set_label('Hs [m]', fontsize=11, fontweight='bold')
            else:
                ax2z.text(0.5, 0.5, 'SnapWave data\nnot available',
                        ha='center', va='center', transform=ax2z.transAxes,
                        fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat'))
            
            ax2z.plot(transect_lons, transect_lats, 'r^', markersize=10,
                    markeredgecolor='white', markeredgewidth=1.5, label='Transects')
            
            # Add transect labels for zoomed view
            for t in transects:
                if zoom_lon_min <= t.longitude <= zoom_lon_max and zoom_lat_min <= t.latitude <= zoom_lat_max:
                    ax2z.annotate(t.id, (t.longitude, t.latitude), 
                                xytext=(5, 5), textcoords='offset points',
                                fontsize=8, color='white', fontweight='bold',
                                bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.7))
            
            ax2z.set_xlabel('Longitude [°E]', fontsize=11)
            ax2z.set_ylabel('Latitude [°N]', fontsize=11)
            ax2z.set_title('B) SnapWave Nearshore Downscaled (Zoomed)', fontsize=12, fontweight='bold')
            ax2z.set_xlim(zoom_extent[0], zoom_extent[1])
            ax2z.set_ylim(zoom_extent[2], zoom_extent[3])
            ax2z.grid(True, alpha=0.3, linestyle='--')
            ax2z.legend(loc='upper right', fontsize=9)
            
            fig_zoom.suptitle(f'Wave Height Forecast (Zoomed): WW3 vs SnapWave - {time_str}',
                        fontsize=14, fontweight='bold', y=0.98)
            
            plt.tight_layout(rect=[0, 0, 0.90, 0.96])
            
            fig_path_zoom = comparison_dir / f"comparison_{time_filename}_zoomed.png"
            plt.savefig(fig_path_zoom, dpi=150, bbox_inches='tight')
            plt.close()
            
            fig_paths.append(fig_path_zoom)

        if (idx + 1) % 5 == 0:
            print(f"    Completed {idx + 1}/{len(time_indices)} figures")

    print(f"  All {len(fig_paths)} comparison figures saved to: {comparison_dir}")

    return comparison_dir


# =============================================================================
# SnapWave Integration Functions
# =============================================================================

def prepare_snapwave_inputs(
    spatial_data: 'xr.Dataset',
    snapwave_template_dir: Path,
    snapwave_run_dir: Path,
    start_time: datetime,
    water_levels: np.ndarray = None,
    constant_dspr: float = 20.0,
    constant_wl: float = 0.5,
    coarsening_factor: int = 1,
    write_windlist: bool = False,
    wind_speed_range: tuple = (5.0, 10.0),
    wind_dir_range: tuple = (50.0, 90.0),
    wind_era5_file: str = None,
    wind_era5_dir: str = None,
    wind_coord_lat: float = 9.1,
    wind_coord_lon: float = 167.4,
    average_period: bool = False
):
    """Prepare SnapWave boundary condition files from WW3 forecast.
    
    Parameters
    ----------
    spatial_data : xr.Dataset
        Spatial wave forecast data from WW3
    snapwave_template_dir : Path
        Path to template SnapWave setup directory
    snapwave_run_dir : Path
        Path where SnapWave will be run
    start_time : datetime
        Start time for SnapWave simulation
    water_levels : np.ndarray, optional
        Time-varying water levels [m] for each timestep in spatial_data.
        If None, uses constant_wl for all timesteps.
    constant_dspr : float
        Constant directional spreading [degrees]
    constant_wl : float
        Constant water level [m] (used if water_levels is None)
    coarsening_factor : int
        Use every Nth timestep (1=all, 2=every 2nd, etc.)
    write_windlist : bool
        If True, write a `windlistfile` containing time, wind speed, wind direction
        (single value for whole grid) in the SnapWave run directory.
    wind_speed_range : tuple
        (min, max) wind speed range [m/s] for random generation (default: 5-10 m/s).
        Ignored if wind_era5_file is provided.
    wind_dir_range : tuple
        (min, max) wind direction range [degrees] for random generation (default: 50-90°).
        Ignored if wind_era5_file is provided.
    wind_era5_file : str, optional
        Path to ERA5 GRIB file to sample wind from. If provided, overrides random generation.
    wind_era5_dir : str, optional
        Directory containing per-year ERA5 GRIB files named like
        'ERA5_meteo_instant_{year}.grib'. If provided, this directory is
        searched first for per-year files; otherwise the directory of
        `wind_era5_file` is used.
    wind_coord_lat : float
        Latitude of ERA5 sample point.
    wind_coord_lon : float
        Longitude of ERA5 sample point.
    average_period : bool
        If True, compute the average peak period across all boundary points for
        each timestep and write that averaged Tp for every boundary point
        (replaces per-point Tp values).
    """
    import shutil
    
    print("\n  Preparing SnapWave inputs...")
    
    # Copy template
    if snapwave_run_dir.exists():
        shutil.rmtree(snapwave_run_dir)
    shutil.copytree(snapwave_template_dir, snapwave_run_dir)
    
    # Read boundary points
    bnd_points = np.loadtxt(snapwave_run_dir / "bndpoints.txt")
    n_bnd_points = len(bnd_points)
    bnd_lons = bnd_points[:, 0]
    bnd_lats = bnd_points[:, 1]
    
    # Apply coarsening
    all_times = len(spatial_data['time'])
    time_indices = np.arange(0, all_times, coarsening_factor)
    n_times = len(time_indices)
    
    if coarsening_factor > 1:
        print(f"  Coarsening: {all_times} → {n_times} timesteps (factor={coarsening_factor})")
    
    times_seconds = np.arange(n_times) * 3600.0 * coarsening_factor
    
    # Prepare water level time series
    if water_levels is not None:
        # Coarsen water levels to match timesteps
        wl_coarsened = water_levels[time_indices]
        print(f"  Using time-varying water levels: {wl_coarsened.min():.3f} to {wl_coarsened.max():.3f} m")
    else:
        wl_coarsened = np.full(n_times, constant_wl)
        print(f"  Using constant water level: {constant_wl:.3f} m")
    
    # Extract at boundary points
    bnd_hs = np.zeros((n_times, n_bnd_points))
    bnd_tp = np.zeros((n_times, n_bnd_points))
    bnd_dir = np.zeros((n_times, n_bnd_points))
    bnd_dspr = np.ones((n_times, n_bnd_points)) * constant_dspr
    bnd_zs = np.zeros((n_times, n_bnd_points))
    
    for i, (lon, lat) in enumerate(zip(bnd_lons, bnd_lats)):
        lon_idx = np.argmin(np.abs(spatial_data['lon'].values - lon))
        lat_idx = np.argmin(np.abs(spatial_data['lat'].values - lat))
        
        bnd_hs[:, i] = spatial_data['hs'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
        bnd_tp[:, i] = spatial_data['tp'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
        bnd_dir[:, i] = spatial_data['dp'].isel(time=time_indices, lon=lon_idx, lat=lat_idx).values.flatten()
        # Apply water level to this boundary point
        bnd_zs[:, i] = wl_coarsened

    # Optionally average Tp across boundary points
    if average_period:
        try:
            avg_tp = np.nanmean(bnd_tp, axis=1)
            bnd_tp = np.tile(avg_tp[:, None], (1, bnd_tp.shape[1]))
            print(f"  Using average Tp across boundary points (average_period=True)")
        except Exception as e:
            print(f"  Warning: could not compute average Tp: {e}. Using original Tp values.")
    
    # Write boundary files
    def write_boundary_file(filename, data, times_sec):
        with open(filename, 'w') as f:
            for t, time_sec in enumerate(times_sec):
                # Write time followed by all boundary point values on same line
                f.write(f"   {time_sec:.7e}")
                for val in data[t, :]:
                    f.write(f"   {val:.7e}")
                f.write("\n")
    
    write_boundary_file(snapwave_run_dir / "boundary_hs.txt", bnd_hs, times_seconds)
    write_boundary_file(snapwave_run_dir / "boundary_tp.txt", bnd_tp, times_seconds)
    write_boundary_file(snapwave_run_dir / "boundary_dir.txt", bnd_dir, times_seconds)
    write_boundary_file(snapwave_run_dir / "boundary_dspr.txt", bnd_dspr, times_seconds)
    write_boundary_file(snapwave_run_dir / "boundary_zs.txt", bnd_zs, times_seconds)
    # Optionally write a single windlistfile (time, wind_speed, wind_dir) sampled from ERA5 at one location
    if write_windlist:
        try:
            times = pd.to_datetime(spatial_data['time'].values)[time_indices]
            start_year = int(times[0].year)
            end_year = int(times[-1].year)
            grib_files = []
            # determine directory to search for per-year ERA5 files
            if wind_era5_dir:
                era_dir = Path(wind_era5_dir)
            else:
                era_dir = Path(wind_era5_file).parent if wind_era5_file else Path('.')

            for yy in range(start_year, end_year + 1):
                candidate = era_dir / f"ERA5_meteo_instant_{yy}.grib"
                if candidate.exists():
                    grib_files.append(str(candidate))

            # fallback to single provided file
            if not grib_files and wind_era5_file and Path(wind_era5_file).exists():
                grib_files = [wind_era5_file]

            n_times = len(times_seconds)
            wind_speeds = np.random.uniform(wind_speed_range[0], wind_speed_range[1], size=n_times)
            wind_dirs = np.random.uniform(wind_dir_range[0], wind_dir_range[1], size=n_times)

            if grib_files:
                print(f"  Opening ERA5 GRIB files: {len(grib_files)}", flush=True)
                ds_w = xr.open_mfdataset(grib_files, engine='cfgrib', combine='by_coords')
                lon_name = 'longitude' if 'longitude' in ds_w.coords else ('lon' if 'lon' in ds_w.coords else None)
                lat_name = 'latitude' if 'latitude' in ds_w.coords else ('lat' if 'lat' in ds_w.coords else None)
                if lon_name is None or lat_name is None:
                    raise RuntimeError('Could not find lon/lat coordinates in ERA5 files')

                u_var = None
                v_var = None
                for name in ['u10', 'u10m', 'u_10m', '10u']:
                    if name in ds_w:
                        u_var = name
                        break
                for name in ['v10', 'v10m', 'v_10m', '10v']:
                    if name in ds_w:
                        v_var = name
                        break

                if u_var is None or v_var is None:
                    raise RuntimeError('u10/v10 variables not found in ERA5 files')

                era_times = pd.to_datetime(ds_w['time'].values)
                era_ts = np.array(era_times.view('int64'))
                target_ts = np.array(times.view('int64'))
                idx_map = np.abs(era_ts[:, None] - target_ts[None, :]).argmin(axis=0)

                sample_lon = float(wind_coord_lon)
                sample_lat = float(wind_coord_lat)
                if ds_w[lon_name].values.max() > 180 and sample_lon < 0:
                    sample_lon = sample_lon + 360

                su = ds_w[u_var].sel({lon_name: sample_lon, lat_name: sample_lat}, method='nearest')
                sv = ds_w[v_var].sel({lon_name: sample_lon, lat_name: sample_lat}, method='nearest')
                uvals = np.atleast_1d(su.values).flatten()
                vvals = np.atleast_1d(sv.values).flatten()

                speed = np.sqrt(uvals**2 + vvals**2)
                # meteorological wind direction (coming from) in degrees
                wd = (270.0 - (np.degrees(np.arctan2(vvals, uvals)))) % 360.0

                if speed.size >= len(idx_map):
                    wind_speeds = speed[idx_map].astype(float)
                else:
                    wind_speeds[:speed.size] = speed.astype(float)

                if wd.size >= len(idx_map):
                    wind_dirs = wd[idx_map].astype(float)
                else:
                    wind_dirs[:wd.size] = wd.astype(float)

                ds_w.close()

            # write single-point windlistfile: time (s) , speed, dir
            with open(snapwave_run_dir / "windlistfile", 'w') as f:
                for t_idx, time_sec in enumerate(times_seconds):
                    f.write(f"   {time_sec:.7e}   {float(wind_speeds[t_idx]):.7e}   {float(wind_dirs[t_idx]):.7e}\n")
            print(f"  Windlist file written: windlistfile (first speed={wind_speeds[0]:.2f} m/s, dir={wind_dirs[0]:.1f}°)")

        except Exception as e:
            print(f"  Warning: could not extract ERA5 wind at point: {e}. Writing constant windlist.")
            n_times = len(times_seconds)
            wind_speeds = np.random.uniform(wind_speed_range[0], wind_speed_range[1], size=n_times)
            wind_dirs = np.random.uniform(wind_dir_range[0], wind_dir_range[1], size=n_times)
            with open(snapwave_run_dir / "windlistfile", 'w') as f:
                for t_idx, time_sec in enumerate(times_seconds):
                    f.write(f"   {time_sec:.7e}   {float(wind_speeds[t_idx]):.7e}   {float(wind_dirs[t_idx]):.7e}\n")
    
    # Update SnapWave.inp
    inp_file = snapwave_run_dir / "SnapWave.inp"
    tref = start_time
    tstart = start_time
    tstop = start_time + timedelta(hours=(n_times-1) * coarsening_factor)
    timestep_seconds = 3600.0 * coarsening_factor
    
    tref_str = tref.strftime("%Y%m%d %H%M%S")
    tstart_str = tstart.strftime("%Y%m%d %H%M%S")
    tstop_str = tstop.strftime("%Y%m%d %H%M%S")
    
    with open(inp_file, 'r') as f:
        lines = f.readlines()
    
    with open(inp_file, 'w') as f:
        for line in lines:
            if line.strip().startswith('tref'):
                f.write(f"tref = {tref_str}\n")
            elif line.strip().startswith('tstart'):
                f.write(f"tstart = {tstart_str}\n")
            elif line.strip().startswith('tstop'):
                f.write(f"tstop = {tstop_str}\n")
            elif line.strip().startswith('timestep'):
                f.write(f"timestep = {timestep_seconds:.1f}\n")
            else:
                f.write(line)
    
    print(f"  SnapWave inputs ready: {n_times} timesteps, Δt={timestep_seconds:.0f}s")


def run_snapwave(
    snapwave_run_dir: Path,
    snapwave_exe: str
) -> bool:
    """Execute SnapWave model.
    
    Parameters
    ----------
    snapwave_run_dir : Path
        Directory containing SnapWave input files
    snapwave_exe : str
        Path to SnapWave executable
    
    Returns
    -------
    bool
        True if successful, False otherwise
    """
    import subprocess
    import os
    
    print("\n  Running SnapWave...")
    
    if not Path(snapwave_exe).exists():
        print(f"  WARNING: SnapWave executable not found: {snapwave_exe}")
        return False
    
    original_dir = Path.cwd()
    
    try:
        os.chdir(snapwave_run_dir)
        
        log_file = snapwave_run_dir / "log.txt"
        with open(log_file, 'w') as log:
            result = subprocess.run(
                [snapwave_exe],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=86400
            )
        
        map_file = snapwave_run_dir / "snapwave_map.nc"
        if map_file.exists():
            print(f"  SnapWave completed successfully")
            return True
        else:
            print(f"  SnapWave failed: output file not created")
            return False
            
    except Exception as e:
        print(f"  ERROR: {e}")
        return False
    finally:
        os.chdir(original_dir)


def extract_snapwave_at_transects(
    snapwave_data: 'xr.Dataset',
    spatial_data: 'xr.Dataset',
    transects: List,
    min_depth: float = 20.0
) -> Dict:
    """Extract SnapWave results at transect locations.
    
    Finds the nearest grid point that is at least at the specified minimum depth.
    This ensures wave conditions are extracted from deep water where the model
    is more reliable, avoiding shallow reef areas.
    
    Parameters
    ----------
    snapwave_data : xr.Dataset
        SnapWave output data
    spatial_data : xr.Dataset
        WW3 spatial data (for fallback Tp)
    transects : list
        List of Transect objects
    min_depth : float, optional
        Minimum water depth [m] for extraction point (default: 20.0).
        The function will find the nearest point with depth >= min_depth.
    
    Returns
    -------
    dict
        Dictionary mapping transect IDs to wave data
    """
    transect_wave_data = {}
    
    mesh_x = snapwave_data['mesh2d_node_x'].values
    mesh_y = snapwave_data['mesh2d_node_y'].values
    
    # Find depth variable (try common names)
    depth_var = None
    depth_values = None
    for var in ['mesh2d_node_z', 'mesh2d_waterdepth', 'depth', 'waterdepth', 'zb', 'bedlevel']:
        if var in snapwave_data.variables:
            depth_var = var
            depth_values = snapwave_data[var].values
            # If it's bed level (negative down), convert to positive depth
            if var in ['zb', 'bedlevel', 'mesh2d_node_z']:
                depth_values = -depth_values  # Convert bed level to depth
            break
    
    if depth_values is None:
        print(f"  WARNING: No depth variable found in SnapWave output. Using nearest point without depth filtering.")
        use_depth_filter = False
    else:
        use_depth_filter = True
        # Handle time-varying depth (e.g., with water level)
        if depth_values.ndim > 1:
            # Use mean depth over time
            depth_values = np.nanmean(depth_values, axis=0)
        print(f"  Using depth filtering: min_depth = {min_depth:.1f} m")
        n_deep = np.sum(depth_values >= min_depth)
        print(f"  Found {n_deep} nodes with depth >= {min_depth:.1f} m (out of {len(depth_values)} total)")
    
    # Find wave height variable
    hs_var = None
    for var in ['hm0', 'Hm0', 'hs']:
        if var in snapwave_data.variables:
            hs_var = var
            break
    
    if not hs_var:
        raise ValueError("No wave height variable found in SnapWave output")
    
    # Find wave period variable
    tp_var = None
    for var in ['tp', 'Tm01']:
        if var in snapwave_data.variables:
            tp_var = var
            break
    
    # Extract at each transect
    for transect in transects:
        distances = np.sqrt((mesh_x - transect.longitude)**2 + 
                           (mesh_y - transect.latitude)**2)
        
        if use_depth_filter:
            # Create mask for points with sufficient depth
            deep_mask = depth_values >= min_depth
            
            if not np.any(deep_mask):
                print(f"  WARNING: No points found with depth >= {min_depth:.1f} m for {transect.id}. Using nearest point.")
                nearest_idx = np.argmin(distances)
            else:
                # Set distance to infinity for shallow points
                masked_distances = np.where(deep_mask, distances, np.inf)
                nearest_idx = np.argmin(masked_distances)
                
                actual_depth = depth_values[nearest_idx]
                actual_distance = distances[nearest_idx]
                print(f"    {transect.id}: using node at depth={actual_depth:.1f}m, distance={actual_distance:.4f}°")
        else:
            nearest_idx = np.argmin(distances)
        
        hs_ts = snapwave_data[hs_var].isel(nmesh2d_node=nearest_idx).values
        
        if tp_var:
            tp_ts = snapwave_data[tp_var].isel(nmesh2d_node=nearest_idx).values
        else:
            # Fallback to WW3 Tp
            lon_idx = np.argmin(np.abs(spatial_data['lon'].values - transect.longitude))
            lat_idx = np.argmin(np.abs(spatial_data['lat'].values - transect.latitude))
            tp_ts = spatial_data['tp'].isel(lon=lon_idx, lat=lat_idx).values
        
        times = snapwave_data['time'].values
        
        transect_wave_data[transect.id] = {
            'time': times,
            'hs': hs_ts,
            'tp': tp_ts,
            'lon': transect.longitude,
            'lat': transect.latitude,
            'extraction_node_idx': nearest_idx,
            'extraction_depth': depth_values[nearest_idx] if use_depth_filter else None
        }
    
    return transect_wave_data


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="WW3-BEWARE2 Wave Runup Forecaster"
    )
    parser.add_argument('--beware2', type=str, required=True,
                        help='Path to BEWARE2 NetCDF database')
    parser.add_argument('--transects', type=str,
                        help='Path to transects shapefile')
    parser.add_argument('--lon', type=float, required=True,
                        help='Offshore longitude for WW3 extraction')
    parser.add_argument('--lat', type=float, required=True,
                        help='Offshore latitude for WW3 extraction')
    parser.add_argument('--wl', type=float, default=0.0,
                        help='Still water level [m above MSL]')
    parser.add_argument('--hours', type=int, default=48,
                        help='Forecast hours (default: 48)')
    parser.add_argument('--profile', type=int, default=0,
                        help='BEWARE2 profile index')
    parser.add_argument('--output', type=str, default='runup_forecast.csv',
                        help='Output CSV file')
    
    args = parser.parse_args()
    
    # Run forecast
    forecaster = WaveRunupForecaster(
        beware2_path=args.beware2,
        transect_shapefile=args.transects
    )
    
    if not args.transects:
        # Add single transect at offshore point if no shapefile
        forecaster.add_transect('T0001', args.lon, args.lat)
    
    results = forecaster.run_forecast(
        offshore_lon=args.lon,
        offshore_lat=args.lat,
        water_level=args.wl,
        forecast_hours=args.hours,
        profile_idx=args.profile
    )
    
    # Save results
    df = forecaster.to_dataframe(results)
    df.to_csv(args.output, index=False)
    print(f"\nResults saved to: {args.output}")
    
    forecaster.close()
