"""Default versus measured beach slopes using interpolated BEWARE factors.

Run: python historical_actual_slopes.py
Uses archived corrected forcing and exact 100-gauge matching probabilities.
Unavailable slopes remain flagged NaN; no slope clipping or default substitution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from beware_ews import BEWARE2Database, ProfileMatcher
from scipy.spatial import cKDTree

EVENTS={'P5':'01_P5_20260311','P3':'02_P3_20260128','Event2014':'03_Event2014'}

def configure_slope_and_friction(db,slope,cf):
    # The excluded-cell count remains recorded in metadata; avoid repeating
    # known empty-cell warnings for every transect in this batch.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='.*negative slope factors excluded.*',category=RuntimeWarning)
        warnings.filterwarnings('ignore',message='Mean of empty slice',category=RuntimeWarning)
        warnings.filterwarnings('ignore',message='Degrees of freedom <= 0 for slice.',category=RuntimeWarning)
        metadata=db.set_beach_slope(slope,method='interpolated')
    if cf!=.05:
        ids=np.flatnonzero(np.isclose(db.ds.CfMod.values,cf,rtol=0,atol=1e-7))
        if len(ids)!=1:raise ValueError(f'Unsupported reef cf={cf}')
        modifier=db.ds.R2CfMod.isel(nCfvariation=int(ids[0])).values
        if not np.isfinite(modifier).all() or (modifier<0).any():raise ValueError('Invalid friction modifiers')
        db.r2_data=db.r2_data*modifier[None,:,:]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Mean of empty slice',category=RuntimeWarning)
            warnings.filterwarnings('ignore',message='Degrees of freedom <= 0 for slice.',category=RuntimeWarning)
            db._build_interpolator()
    return metadata

def precise_forcing(root,event,case,manifest):
    """Reconstruct gauge-row forcing directly, without rounded export CSVs."""
    run=root/'04_flooding_XBeach/04_model_runs/version007_20260922_friction_sweep_v2corr'/EVENTS[event]/'fric_constant'
    for name,digest in manifest['forcing_source_sha256'].items():
        if hashlib.sha256((run/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'Changed forcing archive: {name}')
    x=np.loadtxt(run/'x_reefgrid.grd');y=np.loadtxt(run/'y_reefgrid.grd')
    lines=(run/'loclist.txt').read_text().splitlines()[1:]
    xy=np.array([[float(v) for v in line.split()[:2]] for line in lines])
    distance,js=cKDTree(np.column_stack([x[:,0],y[:,0]])).query(xy)
    if np.max(distance)>.05 or (np.diff(js)<=0).any():raise ValueError('Invalid boundary location order')
    s=np.r_[0,np.cumsum(np.hypot(np.diff(x[:,0]),np.diff(y[:,0])))];locations=s[js]
    hours=24 if event=='Event2014' else 120;source=np.empty((20,hours,2))
    for location,line in enumerate(lines):
        entries=(run/line.split()[2]).read_text().splitlines()[1:]
        assert len(entries)==hours
        for hour,entry in enumerate(entries):
            values={}
            for record in (run/entry.split()[2]).read_text().splitlines():
                fields=record.split('=')
                if len(fields)==2:values[fields[0].strip()]=float(fields[1])
            source[location,hour]=[values['Hm0'],values['Tp']]
    tide=np.loadtxt(run/'tide.txt');wl=np.interp(np.arange(hours)*3600,tide[:,0],tide[:,1])
    mapping=pd.read_csv(case/'transect_mapping.csv');result={}
    for row in mapping.itertuples():
        target=s[int(row.xbeach_gauge_j)];right=min(max(int(np.searchsorted(locations,target,side='right')),1),19);left=right-1
        w=float(np.clip((target-locations[left])/(locations[right]-locations[left]),0,1))
        a=(1-w)*source[left,:,0]**2;b=w*source[right,:,0]**2
        result[row.gauge]=(np.sqrt(a+b),(a*source[left,:,1]+b*source[right,:,1])/(a+b),wl)
    return result

def unavailable_reason(row):
    if not np.isfinite(row.actual_slope):return 'missing_slope'
    if row.quality!='usable':return 'review_fit'
    if not .05<=row.actual_slope<=.20:return 'outside_calibrated_range'
    return 'available'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(r'M:\ews_roi_namur'))
    parser.add_argument('--event',action='append',choices=list(EVENTS))
    parser.add_argument('--cf',type=float,action='append',choices=[.01,.05])
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();root=args.root
    source=root/'04_flooding_BEWARE/04_model_runs/ews_historical_v2corr_100gauges_20261005'
    comparison=root/'04_flooding_BEWARE/05_post_processing/compare_beware_xbeach_v2corr_100gauges_20261005'
    output=args.output or comparison/'interpolated_actual_slopes'
    output.mkdir(parents=True,exist_ok=True)
    slope_file=comparison/'beach_slopes/beach_slopes_100.csv'
    slopes=pd.read_csv(slope_file)
    assert slopes.gauge.tolist()==list(range(1,101))
    slopes['actual_slope_status']=slopes.apply(unavailable_reason,axis=1)
    slopes.to_csv(output/'slopes_and_eligibility.csv',index=False)
    probability=source/'_profiles/Results/Kwaj_v1_Prob_Match.mat'
    db_path=root/'01_data/BEWARE2data.nc'
    matcher=ProfileMatcher(str(probability));db=BEWARE2Database(str(db_path))
    summaries=[];provenance=[];figures={}
    try:
        for event in args.event or list(EVENTS):
            for cf in args.cf or [.01,.05]:
                case=source/EVENTS[event]/f'{event}_XBEACH_FORCING_BEWARE_cf{int(round(cf*100)):02d}_bs10'
                forcing_file=case/'kwajalein_runup_historical.csv';original=pd.read_csv(forcing_file)
                manifest=json.loads((case/'run_manifest.json').read_text())
                assert hashlib.sha256(probability.read_bytes()).hexdigest()==manifest['profile_probability_sha256']
                precise=precise_forcing(root,event,case,manifest)
                rows=[];baseline_error=0.;case_factors=[]
                for slope in slopes.itertuples():
                    p=original[original.gauge==slope.gauge].copy()
                    assert len(p)==(24 if event=='Event2014' else 120)
                    index=matcher.get_transect_index(f'T{slope.gauge:04d}')
                    if index is None:raise ValueError(f'No profile match for gauge {slope.gauge}')
                    p['hour_index']=np.arange(len(p));p['post_spinup']=p.hour_index >= (1 if event=='Event2014' else 12)
                    p['default_slope']=.10;p['actual_slope']=slope.actual_slope;p['actual_slope_status']=slope.actual_slope_status
                    p['slope_method']='interpolated'
                    hs,tp,wl=precise[slope.gauge]
                    p['hs_query_full_precision_m']=np.clip(hs,db.hs_unique.min(),db.hs_unique.max())
                    p['tp_query_full_precision_s']=np.clip(tp,db.tp_unique.min(),db.tp_unique.max())
                    p['wl_query_full_precision_m']=np.clip(wl,db.wl_unique.min(),db.wl_unique.max())
                    p['actual_swl_full_precision_m']=wl
                    for label,value in [('default',.10),('actual',slope.actual_slope)]:
                        result={key:np.full(len(p),np.nan) for key in ['r2_median','r2_mean','r2_low','r2_high']}
                        if label=='default' or slope.actual_slope_status=='available':
                            metadata=configure_slope_and_friction(db,value,cf)
                            result=matcher.query_runup_weighted(p.hs_query_full_precision_m.values,p.tp_query_full_precision_s.values,p.wl_query_full_precision_m.values,index,db,method='gmind')
                            case_factors.append(dict(gauge=slope.gauge,scenario=label,**metadata))
                        for key in ['r2_median','r2_mean','r2_low','r2_high']:p[f'{label}_{key}_m']=result[key]
                        p[f'{label}_z2_m_msl']=result['r2_median']+wl
                    if not np.isfinite(p.default_r2_median_m).all():raise ValueError('Invalid default runup result')
                    if slope.actual_slope_status=='available' and not np.isfinite(p.actual_r2_median_m).all():raise ValueError('Invalid supported-slope runup result')
                    baseline_error=max(baseline_error,float(np.max(np.abs(p.default_r2_median_m-p.r2_median_m))),float(np.max(np.abs(p.default_r2_mean_m-p.r2_mean_m))))
                    p['actual_minus_default_r2_m']=p.actual_r2_median_m-p.default_r2_median_m
                    rows.append(p)
                if baseline_error>1e-6:raise ValueError(f'Baseline changed unexpectedly: {event} cf={cf}: {baseline_error}')
                combined=pd.concat(rows,ignore_index=True);name=f'{event}_cf{int(round(cf*100)):02d}'
                combined.to_csv(output/f'{name}_default_vs_actual_hourly.csv',index=False,float_format='%.8f')
                p=combined[combined.post_spinup & combined.actual_r2_median_m.notna()]
                summaries.append(dict(event=event,cf=cf,gauges=p.gauge.nunique(),gauge_hours=len(p),mean_default_r2_m=p.default_r2_median_m.mean(),mean_actual_r2_m=p.actual_r2_median_m.mean(),mean_actual_minus_default_m=p.actual_minus_default_r2_m.mean(),baseline_max_reproduction_error_m=baseline_error))
                g=combined[combined.post_spinup].groupby('gauge').agg(default=('default_r2_median_m','mean'),actual=('actual_r2_median_m','mean'))
                g.to_csv(output/f'{name}_gauge_means.csv');figures[(event,cf)]=g
                provenance.append(dict(event=event,cf=cf,forcing_source='full-precision archived XBeach boundary files and tide',forcing_source_sha256=manifest['forcing_source_sha256'],forcing_csv=str(forcing_file),forcing_csv_sha256=hashlib.sha256(forcing_file.read_bytes()).hexdigest(),slope_factors=case_factors))
                print('COMPLETED',summaries[-1],flush=True)
        pd.DataFrame(summaries).to_csv(output/'summary.csv',index=False)
        events=args.event or list(EVENTS);cfs=args.cf or [.01,.05]
        fig,axs=plt.subplots(len(cfs),len(events),figsize=(5*len(events),4*len(cfs)),squeeze=False,constrained_layout=True)
        for row,cf in enumerate(cfs):
            for col,event in enumerate(events):
                g=figures[(event,cf)];ax=axs[row,col]
                ax.plot(g.index,g.default,label='Default slope 0.10');ax.plot(g.index,g.actual,'o-',ms=3,label='Actual slope, interpolated')
                ax.set(title=f'{event}, reef cf={cf}',xlabel='Gauge number',ylabel='Mean post-spinup R₂% [m above SWL]');ax.grid(alpha=.2)
        axs[0,0].legend(fontsize=8)
        fig.suptitle('BEWARE default versus measured beach slopes\nActual estimates only for usable slopes within 0.05–0.20; gaps remain unavailable')
        fig.savefig(output/'default_vs_actual_runup.png',dpi=170);plt.close(fig)
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [slope_file,probability,db_path,Path(__file__),Path(__file__).parent/'beach_slope.py',Path(__file__).parent/'beware_ews.py']}
        (output/'manifest.json').write_text(json.dumps(dict(method='interpolated',unavailable_policy='NaN; never clip slope or silently substitute default',source_sha256=hashes,cases=provenance),indent=2))
        shutil.copy2(Path(__file__),output/Path(__file__).name)
        print('OUTPUT',output,flush=True)
    finally:db.ds.close()

if __name__=='__main__':main()
