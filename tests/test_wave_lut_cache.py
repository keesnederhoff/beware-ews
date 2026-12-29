"""Run with python -m unittest discover -s tests -p test_wave_lut_cache.py."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

import test_wave_lut_multipart as synth
import wave_lut as wl

J, I = synth.QUERY_CELL


class CacheTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.nc, self.bcw = synth.write_part(Path(tmp.name) / 'lut', synth.all_scenarios())
        self.cache = self.nc.with_name(self.nc.name + '.cache.npz')

    def forecast(self):
        """Features, point values, maps and transect output of one small forecast."""
        lut = wl.load_lut(self.nc, self.bcw, include_wind=True)
        try:
            pt = wl.lut_values_at_point(lut, 167.0 + 0.1 * I, 9.0 + 0.1 * J)
            f = {'hs': np.array([1.7]), 'tp': np.array([10.0]), 'dir': np.array([45.0]), 'wnd': np.array([7.0])}
            r = wl.run_lut_downscaling(lut, np.array(['2026-01-01'], dtype='datetime64[ns]'), f, hs_at_query_cell=pt)
            t = wl.extract_lut_at_transects(r, [SimpleNamespace(id='T1', latitude=9.21, longitude=167.32)], min_depth=50.0)
            return [lut['features'], pt, *(r['maps_dict'][k] for k in ('hs', 'tp', 'dir')), t['T1']['hs']]
        finally:
            lut['ds'].close()

    def assert_same(self, a, b):
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_second_run_is_equal_and_scans_nothing(self):
        with mock.patch.object(wl, '_lut_cached', lambda ds, key, compute: compute()):
            plain = self.forecast()
        self.assertFalse(self.cache.exists())
        self.assert_same(plain, self.forecast())
        with np.load(self.cache) as z:
            self.assertEqual(set(z.files), {'stamp', 'wind_speed', 'mean_depth', f'hsign_n{len(plain[0])}_j{J}_i{I}'})
        with mock.patch.object(wl, '_mean_depth_map', side_effect=AssertionError('scanned again')), \
                mock.patch.object(wl.np, 'savez', side_effect=AssertionError('computed again')):
            self.assert_same(plain, self.forecast())

    def test_changed_lut_is_not_served_from_the_old_cache(self):
        self.forecast()
        scen = [(h, t, d, 2 * w) for h, t, d, w in synth.all_scenarios()]
        synth.write_part(self.nc.parent, scen)
        st = self.nc.stat()
        os.utime(self.nc, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        self.assertEqual(sorted(set(self.forecast()[0][:, 3])), [10.0, 20.0])

    def test_damaged_cache_is_rebuilt(self):
        plain = self.forecast()
        self.cache.write_bytes(b'not a zip file')
        self.assert_same(plain, self.forecast())
        with np.load(self.cache) as z:
            self.assertIn('mean_depth', z.files)

    def test_unwritable_folder_still_gives_the_result(self):
        with mock.patch.object(wl.np, 'savez', side_effect=PermissionError('read-only')):
            a = self.forecast()
        self.assertFalse(self.cache.exists())
        self.assert_same(a, self.forecast())


if __name__ == '__main__':
    unittest.main()
