import unittest

import numpy as np
import pandas as pd

from modelling import train_arima


class TrainArimaTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.0005, 0.02, size=120)
        self.data = pd.DataFrame(
            {"Close": 20_000 * np.exp(np.cumsum(returns))},
            index=pd.date_range("2023-01-01", periods=len(returns), freq="D"),
        )

    def test_auto_order_selection_returns_holdout_and_forecast(self):
        result = train_arima(self.data, forecast_days=7)
        (
            history,
            test,
            predictions,
            rmse,
            baseline_rmse,
            rolling_rmse,
            rolling_baseline_rmse,
            rolling_horizon,
            rolling_coverage,
            calibration_count,
            interval_calibrated,
            order,
            forecast,
            lower,
            upper,
        ) = result

        self.assertEqual(len(test), len(predictions))
        self.assertEqual(len(forecast), 7)
        self.assertEqual(len(lower), 7)
        self.assertEqual(len(upper), 7)
        self.assertGreaterEqual(rmse, 0)
        self.assertGreaterEqual(baseline_rmse, 0)
        self.assertGreaterEqual(rolling_rmse, 0)
        self.assertGreaterEqual(rolling_baseline_rmse, 0)
        self.assertEqual(rolling_horizon, 7)
        self.assertIsNotNone(rolling_coverage)
        self.assertEqual(calibration_count, 0)
        self.assertFalse(interval_calibrated)
        self.assertIn(order, [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)])
        self.assertTrue((lower <= upper).all())
        self.assertEqual(history.index[-1], forecast.index[0] - pd.Timedelta(days=1))

    def test_lower_coverage_produces_a_narrower_interval(self):
        rng = np.random.default_rng(42)
        returns = rng.normal(0.0005, 0.02, size=1_300)
        calibration_data = pd.DataFrame(
            {"Close": 20_000 * np.exp(np.cumsum(returns))},
            index=pd.date_range(
                "2023-01-01",
                periods=len(returns),
                freq="D",
            ),
        )
        result_80 = train_arima(
            calibration_data,
            order=(0, 1, 0),
            forecast_days=7,
            interval_alpha=0.2,
        )
        result_95 = train_arima(
            calibration_data,
            order=(0, 1, 0),
            forecast_days=7,
            interval_alpha=0.05,
        )
        lower_80, upper_80 = result_80[-2:]
        lower_95, upper_95 = result_95[-2:]

        self.assertGreaterEqual(result_80[9], 100)
        self.assertTrue(result_80[10])
        self.assertTrue(((upper_80 - lower_80) < (upper_95 - lower_95)).all())


if __name__ == "__main__":
    unittest.main()
