"""Run with python -m unittest discover -s tests -p test_predict_tide.py.

Checks predict_tide against hourly NOAA CO-OPS predictions (datum MSL, UTC) saved in _testdata: Kwajalein 1820000 and
Guam 1630000, 30 days each in June 2015, June 2026 and Dec 2026 - Jan 2027 (different phases of the 18.6-year cycle).
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import beware_ews as be

DATA = Path(__file__).resolve().parent / '_testdata'
STATIONS = {'noaa_predictions_1820000_kwajalein.csv': be.get_kwajalein_constituents,
            'noaa_predictions_1630000_guam.csv': be.get_guam_constituents}
MAX_RMSE = 0.08    # m, includes the offset between the two mean levels
MIN_R = 0.99
MAX_LAG_MIN = 10   # minutes


class PredictTideTests(unittest.TestCase):
    def test_matches_noaa_predictions(self):
        for name, constants in STATIONS.items():
            df = pd.read_csv(DATA / name, parse_dates=['time_utc'])
            for period, g in df.groupby(df.time_utc.dt.year.where(df.time_utc.dt.month == 6, 'winter')):
                t, noaa = g.time_utc.to_numpy(), g.tide_m_msl.to_numpy()
                tide = be.predict_tide(t, constants())
                rmse, r = np.sqrt(np.mean((tide - noaa) ** 2)), np.corrcoef(tide, noaa)[0, 1]
                lags = np.arange(-60, 61, 2)
                best = lags[np.argmax([np.corrcoef(be.predict_tide(t + np.timedelta64(int(m), 'm'), constants()), noaa)[0, 1]
                                       for m in lags])]
                print(f"{name[17:-4]} {period}: R {r:.4f}, RMSE {rmse:.3f} m, bias {np.mean(tide - noaa):+.3f} m, "
                      f"lag {best} min, max {tide.max():.2f} (NOAA {noaa.max():.2f})")
                with self.subTest(station=name, period=period):
                    self.assertGreater(r, MIN_R)
                    self.assertLess(rmse, MAX_RMSE)
                    self.assertLessEqual(abs(best), MAX_LAG_MIN)

    def test_argument_speeds_match_the_noaa_speeds(self):
        d = np.array([9000.0, 9000.0 + 1 / 24])
        for name, p in be.get_kwajalein_constituents().items():
            _, vu = be._tide_f_vu(name, d)
            self.assertAlmostEqual((vu[1] - vu[0]) % 360.0, p['speed'], delta=0.002, msg=name)   # the slow drift of u adds up to 0.0012

    def test_unknown_constituent_raises(self):
        with self.assertRaises(KeyError):
            be.predict_tide(np.array(['2026-01-01'], dtype='datetime64[s]'), {'XX9': {'amplitude': 1.0, 'phase': 0.0}})


if __name__ == '__main__':
    unittest.main()
