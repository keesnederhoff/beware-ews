"""Run with python -m unittest discover -s tests -p test_wave_lut_multipart.py.

Synthetic LUT parts mimic the variable layout of the real SWAN LUT netCDF
(wavm-waves-D41_200-400_m.nc): dims (time, nmax, mmax), 2-D x/y cell centres,
kcs, hsign/rtp/dir/windu/windv/depth.
"""
import sys
import tempfile
import unittest
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import wave_lut as wl

HS = [1.0, 2.0, 3.0, 4.0]
TP = [8.0, 12.0]
DIR = [0.0, 90.0, 180.0, 270.0]
WND = [5.0, 10.0]
NY, NX = 5, 6
HS_FACTOR = 0.8          # LUT Hs at the query cell = HS_FACTOR * BCW Hs
QUERY_CELL = (2, 3)      # (j, i)


def all_scenarios():
    return [(h, t, d, w) for h, t, d, w in product(HS, TP, DIR, WND)]


def write_part(folder: Path, scen, x_shift=0.0, drop_bcw_row=False):
    """Write one LUT part (netCDF + BCW) for the list of (hs, tp, dir, wnd) scenarios."""
    folder.mkdir(parents=True, exist_ok=True)
    n = len(scen)
    jj, ii = np.meshgrid(np.arange(NY), np.arange(NX), indexing='ij')
    x = 167.0 + 0.1 * ii + x_shift
    y = 9.0 + 0.1 * jj
    kcs = np.ones((NY, NX), dtype='int32')
    kcs[0, 0] = 0
    hs = np.array([s[0] for s in scen])[:, None, None]
    tp = np.array([s[1] for s in scen])[:, None, None]
    dr = np.array([s[2] for s in scen])[:, None, None]
    wnd = np.array([s[3] for s in scen])[:, None, None]
    spatial = 1.0 + 0.01 * (jj * NX + ii)[None]
    hsign = (HS_FACTOR * hs * spatial).astype('float32')
    rtp = (tp * spatial).astype('float32')
    dirmap = (dr + 0.1 * spatial).astype('float32')
    wu = (wnd * np.ones((1, NY, NX))).astype('float32')
    land = ~(kcs == 1)
    for a in (hsign, rtp, dirmap):
        a[:, land] = -999.0
    dims = ('time', 'nmax', 'mmax')
    ds = xr.Dataset(
        {
            'kcs': (('nmax', 'mmax'), kcs),
            'hsign': (dims, hsign), 'rtp': (dims, rtp), 'dir': (dims, dirmap),
            'depth': (dims, np.full((n, NY, NX), 100.0, dtype='float32')),
            'windu': (dims, wu), 'windv': (dims, np.zeros_like(wu)),
        },
        coords={'x': (('nmax', 'mmax'), x), 'y': (('nmax', 'mmax'), y),
                'time': ('time', np.arange(n, dtype=float))},
    )
    nc_path = folder / 'wavm-waves-D41_200-400_m.nc'
    ds.to_netcdf(nc_path)
    rows = scen[:-1] if drop_bcw_row else scen
    lines = ["location             'north'", "time-function        'non-equidistant'"]
    lines += [f"{60 * k:<7d} {s[0]:.2f} {s[1]:.2f} {s[2]:.1f} 16.0" for k, s in enumerate(rows)]
    bcw_path = folder / 'wave_conditions_with_wind.bcw'
    bcw_path.write_text("\n".join(lines) + "\n")
    return nc_path, bcw_path


def make_parts(root: Path):
    scen = all_scenarios()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(scen))          # parts are not grid-ordered
    scen = [scen[k] for k in order]
    cut = 40
    p1 = write_part(root / 'part1', scen[:cut])
    p2 = write_part(root / 'part2', scen[cut:])
    full = write_part(root / 'full', scen)
    return p1, p2, full


class MultipartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name)
        cls.p1, cls.p2, cls.full = make_parts(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_two_parts_equal_combined_file(self):
        multi = wl.load_lut([self.p1[0], self.p2[0]], [self.p1[1], self.p2[1]], include_wind=True)
        one = wl.load_lut(self.full[0], self.full[1], include_wind=True)
        self.addCleanup(lambda: [d.close() for d in multi['datasets'] + one['datasets']])
        np.testing.assert_array_equal(multi['features'], one['features'])
        for role in ('hs', 'tp', 'dir'):
            self.assertTrue(hasattr(multi['maps_dict'][role].data, 'dask'))   # still lazy
            np.testing.assert_array_equal(multi['maps_dict'][role].values, one['maps_dict'][role].values)
        q = np.array([[2.5, 9.0, 45.0, 7.0], [1.2, 11.0, 300.0, 5.0], [3.9, 8.0, 180.0, 10.0]])
        a = wl.interpolate_maps_linear(multi['features'], multi['maps_dict'], q)
        b = wl.interpolate_maps_linear(one['features'], one['maps_dict'], q)
        for role in a:
            np.testing.assert_allclose(a[role], b[role], equal_nan=True)
        self.assertEqual(len(multi['datasets']), 2)

    def test_mismatched_bcw_length_raises(self):
        bad = write_part(self.root / 'bad', all_scenarios()[:10], drop_bcw_row=True)
        with self.assertRaises(ValueError):
            wl.load_lut([self.p1[0], bad[0]], [self.p1[1], bad[1]], include_wind=True)

    def test_grid_mismatch_raises(self):
        shifted = write_part(self.root / 'shift', all_scenarios()[:10], x_shift=0.05)
        with self.assertRaises(ValueError):
            wl.load_lut([self.p1[0], shifted[0]], [self.p1[1], shifted[1]], include_wind=True)

    def test_list_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            wl.load_lut([self.p1[0], self.p2[0]], [self.p1[1]], include_wind=True)

    def test_single_part_bcw_mismatch_still_warns(self):
        bad = write_part(self.root / 'bad1', all_scenarios()[:10], drop_bcw_row=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            lut = wl.load_lut(bad[0], bad[1], include_wind=True)
        self.assertEqual(lut['features'].shape[0], 9)
        self.assertTrue(any('BCW supplied' in str(x.message) for x in w))


class RekeyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        cls.p1, cls.p2, cls.full = make_parts(root)
        cls.lut = wl.load_lut(cls.full[0], cls.full[1], include_wind=True)
        cls.addClassCleanup(lambda: [d.close() for d in cls.lut['datasets']])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_point_value_nearest_valid_cell(self):
        j, i = QUERY_CELL
        spatial = 1.0 + 0.01 * (j * NX + i)
        v = wl.lut_values_at_point(self.lut, 167.0 + 0.1 * i + 0.01, 9.0 + 0.1 * j - 0.01)
        np.testing.assert_allclose(v, HS_FACTOR * self.lut['features'][:, 0] * spatial, rtol=1e-6)
        # a point sitting on the inactive corner cell must snap to a valid neighbour
        v0 = wl.lut_values_at_point(self.lut, 167.0, 9.0)
        self.assertTrue(np.all(v0 > 0))

    def test_rekey_scales_query_hs(self):
        feats = self.lut['features']
        hs_cell = HS_FACTOR * feats[:, 0]                 # spatial factor 1 for this synthetic cell
        q = np.array([[2.0, 10.0, 45.0, 7.0]])
        new, diag = wl.rekey_query_hs(feats, hs_cell, q)
        self.assertAlmostEqual(new[0, 0], 2.5, places=6)
        np.testing.assert_array_equal(new[0, 1:], q[0, 1:])
        self.assertEqual(diag['n_rekeyed'], 1)
        self.assertAlmostEqual(diag['mean_ratio'], 1.25, places=6)

    def test_rekey_clamps_and_keeps_nan(self):
        feats = self.lut['features']
        hs_cell = HS_FACTOR * feats[:, 0]
        q = np.array([[10.0, 10.0, 45.0, 7.0], [np.nan, 10.0, 45.0, 7.0]])
        new, diag = wl.rekey_query_hs(feats, hs_cell, q)
        self.assertAlmostEqual(new[0, 0], max(HS))
        self.assertTrue(np.isnan(new[1, 0]))

    def test_rekey_few_levels_keeps_original(self):
        feats = self.lut['features']
        hs_cell = HS_FACTOR * feats[:, 0]
        keep = ~((feats[:, 0] != 1.0) & (feats[:, 1] == 12.0))    # Tp=12 has only Hs=1 left
        sub = feats[keep]
        q = np.array([[2.0, 12.0, 90.0, 5.0]])
        new, diag = wl.rekey_query_hs(sub, hs_cell[keep], q)
        self.assertEqual(new[0, 0], 2.0)
        self.assertEqual(diag['n_rekeyed'], 0)


    def test_scaling_closes_and_keeps_fill(self):
        maps = np.array([[[1.5, -999.0]], [[2.0, np.nan]], [[1.0, 1.0]], [[1.0, 1.0]]])
        out, s = wl.scale_hs_to_forcing(maps, [1.5, 2.0, 1.0, 1.0], [2.4, 2.0, 9.0, np.nan])
        np.testing.assert_allclose(s, [1.6, 1.0, 2.0, 1.0])
        self.assertAlmostEqual(out[0, 0, 0], 2.4)
        self.assertEqual(out[0, 0, 1], -999.0)
        self.assertTrue(np.isnan(out[1, 0, 1]))

    def test_downscaling_matches_forcing_beyond_lut_range(self):
        hs_cell = wl.lut_values_at_point(self.lut, 167.0 + 0.1 * QUERY_CELL[1], 9.0 + 0.1 * QUERY_CELL[0])
        top = 1.2 * hs_cell.max()                         # 20 % above what the LUT can deliver at this cell
        f = {'hs': np.array([top]), 'tp': np.array([10.0]), 'dir': np.array([45.0]), 'wnd': np.array([7.0])}
        r = wl.run_lut_downscaling(self.lut, np.array(['2026-01-01'], dtype='datetime64[ns]'), f, hs_at_query_cell=hs_cell)
        self.assertAlmostEqual(float(r['maps_dict']['hs'][0, QUERY_CELL[0], QUERY_CELL[1]]), top, places=4)


if __name__ == '__main__':
    unittest.main()
