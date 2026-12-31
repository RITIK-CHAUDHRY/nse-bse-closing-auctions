"""Check the two original forecast runs against their recorded gains in percent."""

import csv
import unittest
from pathlib import Path
from statistics import fmean

ESTIMATES = Path(__file__).resolve().parents[1] / "outputs" / "analysis"


def rows(name):
    with (ESTIMATES / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


@unittest.skipUnless(any(ESTIMATES.glob("*.csv")), "Run the full analysis first.")
class ForecastRegressionTests(unittest.TestCase):
    def check_window(self, scheme, days, expected):
        scores = [
            row
            for row in rows("forecast_scores.csv")
            if row["scheme"] == scheme
            and row["period"] == "all"
            and row["benchmark"] == "auction"
            and row["competitor"] == "both"
        ]
        self.assertEqual(len(scores), 1)
        score = scores[0]
        self.assertEqual(int(score["dates"]), days)
        self.assertLess(abs(float(score["gain_pct"]) - expected), 1e-7)

        # Reconstruct the gain directly from losses, with equal weight per trading day.
        daily = [
            row for row in rows("forecast_daily.csv") if row["scheme"] == scheme
        ]
        self.assertEqual(len(daily), days)
        self.assertEqual(len({row["date"] for row in daily}), days)
        base = fmean(float(row["loss_auction"]) for row in daily)
        both = fmean(float(row["loss_both"]) for row in daily)
        self.assertLess(abs(100 * (1 - both / base) - expected), 1e-7)

    def test_original_42_dates(self):
        self.check_window("primary", 42, -0.00880666859)

    def test_all_clean_dates(self):
        self.check_window("clean", 90, -0.0510134245)


if __name__ == "__main__":
    unittest.main()
