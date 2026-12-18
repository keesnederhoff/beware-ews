"""Run with python -m unittest discover -s tests -p test_beach_slope.py."""
import sys
from pathlib import Path
import tempfile
from contextlib import nullcontext
import unittest
import numpy as np
import xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from beach_slope import BeachSlopeComponents, exact_slope_factor, interpolated_slope_factor
from beware_ews import BEWARE2Database, ProfileMatcher
from historical_actual_slopes import configure_slope_and_friction


def database():
    hs, tp, wl = np.meshgrid([1., 2.], [8., 12.], [0., 1.], indexing='ij')
    return xr.Dataset({
        'Hs': ('nConditions', hs.ravel()), 'Tp': ('nConditions', tp.ravel()),
        'WL': ('nConditions', wl.ravel()),
        'RRPId': (('nChars', 'nProfiles'), np.array([['a', 'b']], dtype='U1')),
        'R2data': (('nR2estimates', 'nConditions', 'nProfiles'), np.ones((5, 8, 2))*2),
        'BsMod': ('nBsvariation', np.array([.05, .20], dtype=np.float32)),
        'R2BsMod': (('nBsvariation', 'nConditions', 'nProfiles'), np.stack([np.ones((8,2))*.8,np.ones((8,2))*1.3]))})


class SlopeTests(unittest.TestCase):
    def test_exact_components_not_total_runup_scaling(self):
        alpha=(.07/.10)**(1/np.e)
        inc=BeachSlopeComponents(*[np.array([[v]]) for v in [0,0,0,2]])
        np.testing.assert_allclose(exact_slope_factor(.07,inc,(5,1,1)),alpha)
        ig=BeachSlopeComponents(*[np.array([[v]]) for v in [1,0,2,0]])
        np.testing.assert_allclose(exact_slope_factor(.07,ig,(5,1,1)),1)
        mixed=BeachSlopeComponents(*[np.array([[v]]) for v in [1,.2,2,3]])
        expected=(1+alpha*.2+.5*np.hypot(2,alpha*3))/(1+.2+.5*np.hypot(2,3))
        np.testing.assert_allclose(exact_slope_factor(.07,mixed,(5,1,1)),expected)
        np.testing.assert_array_equal(exact_slope_factor(.10,mixed,(5,1,1)),1)

    def test_interpolation_and_stored_endpoints(self):
        ds=database(); shape=ds.R2data.shape
        np.testing.assert_allclose(interpolated_slope_factor(.07,ds,shape),.88,atol=1e-7)
        for s,index in [(.05,0),(.20,1)]:
            np.testing.assert_array_equal(interpolated_slope_factor(s,ds,shape),ds.R2BsMod.values[index])
        np.testing.assert_array_equal(interpolated_slope_factor(.10,ds,shape),1)

    def test_invalid_inputs_and_missing_components(self):
        ds=database(); shape=ds.R2data.shape
        for slope in [.04,.21,np.nan,np.inf]:
            with self.assertRaises(ValueError): interpolated_slope_factor(slope,ds,shape)
        with self.assertRaisesRegex(ValueError,'requires BeachSlopeComponents'):
            exact_slope_factor(.07,None,shape)
        bad=BeachSlopeComponents(*[np.zeros((8,2))]*4)
        with self.assertRaisesRegex(ValueError,'positive'): exact_slope_factor(.07,bad,shape)
        bad=BeachSlopeComponents(np.ones((8,2)),np.zeros((8,2)),np.ones((8,2))*-1,np.ones((8,2)))
        with self.assertRaisesRegex(ValueError,'nonnegative'): exact_slope_factor(.07,bad,shape)

    def test_query_caches_and_nonaccumulating_updates(self):
        with nullcontext(Path(__file__).resolve().parent / '_testdata') as tmp:
            tmp.mkdir(exist_ok=True)
            path=Path(tmp)/'db.nc';database().to_netcdf(path,engine='scipy')
            db=BEWARE2Database(str(path),beach_slope=.07)
            try:
                np.testing.assert_allclose(db.query_runup_all_profiles([1],[8],[0],method='nearest')[0],1.76,atol=1e-7)
                db.set_beach_slope(.05)
                np.testing.assert_allclose(db.r2_data,1.6)
                db.set_beach_slope(.10)
                np.testing.assert_array_equal(db.r2_data,db.ds.R2data.values)
                with self.assertRaises(ValueError): db.set_beach_slope(.07,method='exact')
                np.testing.assert_array_equal(db.r2_data,db.ds.R2data.values)
                components=BeachSlopeComponents(*[np.ones((8,2))*v for v in [1,.2,2,3]])
                db.set_beach_slope(.07,method='exact',components=components)
                expected=2*exact_slope_factor(.07,components,db.r2_data.shape)
                np.testing.assert_allclose(db.r2_data,expected)
                np.testing.assert_allclose(db._r2_mean,expected.mean(axis=0))
                matcher=ProfileMatcher.__new__(ProfileMatcher)
                matcher.prob_in_db_order=lambda index,database: np.array([.5,.5])
                result=matcher.query_runup_weighted([1.5],[10],[.5],0,db,method='gmind')
                np.testing.assert_allclose(result['r2_mean'],expected.mean())
                np.testing.assert_allclose(result['r2_median'],expected.mean())
            finally: db.ds.close()

    def test_component_file_alignment_and_dimensions(self):
        ds=database()
        components=ds[['Hs','Tp','WL','RRPId']].copy()
        components.attrs['reference_beach_slope']=.10
        for name,value in zip(BeachSlopeComponents.__dataclass_fields__,[1,.2,2,3]):
            components[name]=(('nProfiles','nConditions'),np.ones((2,8))*value)
        with nullcontext(Path(__file__).resolve().parent / '_testdata') as tmp:
            tmp.mkdir(exist_ok=True)
            path=Path(tmp)/'components.nc';components.to_netcdf(path,engine='scipy')
            c=BeachSlopeComponents.from_netcdf(path,ds)
            self.assertEqual(c.eta_surf.shape,(8,2))
            components['Hs']=components.Hs+1;components.to_netcdf(path,engine='scipy')
            with self.assertRaisesRegex(ValueError,'axis order'): BeachSlopeComponents.from_netcdf(path,ds)

    def test_real_database_endpoints(self):
        path=Path(r'M:\ews_roi_namur\01_data\BEWARE2data.nc')
        if not path.exists(): self.skipTest('Local production database unavailable')
        db=BEWARE2Database(str(path))
        try:
            baseline=db.r2_data.copy()
            for slope in [.05,.20]:
                db.set_beach_slope(slope)
                i=np.flatnonzero(np.isclose(db.ds.BsMod.values,slope))[0]
                expected=baseline*db.ds.R2BsMod.values[i]
                expected[expected<0]=np.nan
                np.testing.assert_array_equal(db.r2_data,expected)
            db.set_beach_slope(.07)
            self.assertFalse(np.any(db.r2_data<0))
            self.assertTrue(db.slope_correction_metadata['approximate'])
            db.set_beach_slope(.10);np.testing.assert_array_equal(db.r2_data,baseline)
        finally: db.ds.close()

    def test_slope_then_friction_does_not_accumulate(self):
        path=Path(r'M:\ews_roi_namur\01_data\BEWARE2data.nc')
        if not path.exists(): self.skipTest('Local production database unavailable')
        db=BEWARE2Database(str(path))
        try:
            configure_slope_and_friction(db,.07,.01)
            first=db.r2_data.copy()
            configure_slope_and_friction(db,.07,.01)
            np.testing.assert_array_equal(db.r2_data,first)
            configure_slope_and_friction(db,.10,.05)
            np.testing.assert_array_equal(db.r2_data,db.ds.R2data.values)
            configure_slope_and_friction(db,.10,.01)
            index=np.flatnonzero(np.isclose(db.ds.CfMod.values,.01))[0]
            expected=db.ds.R2data.values.astype(float)*db.ds.R2CfMod.values[index][None,:,:]
            np.testing.assert_array_equal(db.r2_data,expected)
        finally:db.ds.close()


if __name__=='__main__': unittest.main()
