"""Check the exchange manifest and verify a fresh run against the paper."""

import csv
import hashlib
import unittest
from collections import Counter
from pathlib import Path, PurePosixPath
from statistics import fmean, median
from urllib.parse import urlsplit

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
OUTPUTS = PROJECT / "outputs"
ESTIMATES = OUTPUTS / "analysis"
FULL_RUN = any(ESTIMATES.glob("*.csv"))
RUN_FIRST = "Run python reproduce.py --archive PATH or --download first."

# Digest of the original, unrounded CSVs in filename order, recorded before packaging.
ESTIMATE_SHA256 = "d3bc8c92b0880090a69a5a7c7e1f8273ad19bad4f72293fcb223ca7316499294"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(name):
    return read_rows(ESTIMATES / f"{name}.csv")


def one(name, **filters):
    (row,) = [r for r in table(name) if all(r[k] == v for k, v in filters.items())]
    return row


class RepositoryChecks(unittest.TestCase):
    def test_report_manifest(self):
        files = read_rows(PROJECT / "data" / "manifest.csv")
        self.assertEqual(len(files), 1342)
        self.assertEqual(len({r["file"] for r in files}), len(files))
        self.assertEqual(sum(int(r["bytes"]) for r in files), 614397245)
        for row in files:
            path = PurePosixPath(row["path"])
            self.assertIn(str(path.parent), {"raw", "coverage", "broader/raw"})
            self.assertEqual(path.name, row["file"])
            self.assertEqual(urlsplit(row["url"]).scheme, "https")
            self.assertRegex(row["sha256"], r"^[a-f0-9]{64}$")
            if path.suffix == ".json":
                self.assertRegex(row["canonical_sha256"], r"^[a-f0-9]{64}$")
        days = sorted(r["file"][4:12] for r in files if r["file"].startswith("NSE_"))
        self.assertEqual(len(set(days)), 617)
        auction_days = [d for d in days if d >= "20260803"]
        self.assertEqual(len(auction_days), 104)
        for prefix, dates in (("NSE", days), ("BSE", days), ("CAS", auction_days)):
            self.assertEqual(
                sorted(r["file"][4:12] for r in files if r["file"].startswith(prefix + "_")),
                dates,
            )

    def test_paper_files(self):
        for number, count in [(1, 5), (2, 4), (3, 5)]:
            rows = read_rows(RESULTS / f"Table{number}.csv")
            self.assertEqual(len(rows), count)
            self.assertTrue(all(len(row) == 5 and all(row.values()) for row in rows))
        for number in (1, 2):
            image = (RESULTS / f"Figure{number}.png").read_bytes()
            self.assertTrue(image.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(image.endswith(b"IEND\xaeB\x60\x82"))


@unittest.skipUnless(FULL_RUN, RUN_FIRST)
class ReplicationChecks(unittest.TestCase):
    def test_exchange_calendar(self):
        days = [r["date"].replace("-", "") for r in table("calendar")]
        reports = read_rows(PROJECT / "data" / "manifest.csv")
        nse = sorted(r["file"][4:12] for r in reports if r["file"].startswith("NSE_"))
        self.assertEqual(days, nse)

    def test_54_csv_files(self):
        files = sorted(ESTIMATES.glob("*.csv"), key=lambda f: f.name)
        self.assertEqual(len(files), 54)
        digest = hashlib.sha256()
        for file in files:
            checksum = hashlib.sha256(file.read_bytes()).hexdigest()
            digest.update(f"{checksum}  {file.name}\n".encode("utf-8"))
        self.assertEqual(digest.hexdigest(), ESTIMATE_SHA256, "Analytical CSV bytes differ.")

    def test_paper_outputs(self):
        for subdir, names in [
            ("tables", ("Table1.csv", "Table2.csv", "Table3.csv")),
            ("figures", ("Figure1.png", "Figure2.png")),
        ]:
            for name in names:
                with self.subTest(file=name):
                    new = (OUTPUTS / subdir / name).read_bytes()
                    original = (RESULTS / name).read_bytes()
                    self.assertTrue(new == original, f"{name} differs from the paper copy.")

    def test_closing_gap(self):
        daily = table("dispersion_daily")
        self.assertEqual(
            Counter(r["state"] for r in daily),
            {"pre": 513, "launch": 25, "autumn": 61, "dec": 18},
        )
        self.assertEqual(sum(int(r["n"]) for r in daily), 126415)
        pre = [float(r["median"]) for r in daily if "2026-05-06" <= r["date"] <= "2026-07-31"]
        post = [float(r["median"]) for r in daily if r["state"] == "autumn"]
        self.assertEqual((len(pre), len(post)), (61, 61))
        result = one("dispersion_tests", stage="autumn", metric="median", block="5")
        self.assertAlmostEqual(fmean(pre), float(result["pre"]), places=8)
        self.assertAlmostEqual(fmean(post), float(result["post"]), places=8)
        self.assertAlmostEqual(fmean(post) - fmean(pre), float(result["delta"]), places=8)
        self.assertEqual(round(fmean(post) - fmean(pre), 2), 11.93)

    def test_block_lengths_use_the_same_windows(self):
        estimates = [
            row
            for row in table("dispersion_tests")
            if row["stage"] == "autumn" and row["metric"] == "median"
        ]
        self.assertCountEqual([r["block"] for r in estimates], ["1", "5", "10"])
        for row in estimates:
            self.assertEqual((row["first_pre"], row["last_pre"]), ("2026-05-06", "2026-07-31"))
            self.assertEqual((row["first"], row["last"]), ("2026-09-07", "2026-12-04"))
            self.assertEqual((row["n_pre"], row["n_post"]), ("61", "61"))
            self.assertEqual(row["delta"], estimates[0]["delta"])
            self.assertLess(float(row["lo"]), float(row["delta"]))
            self.assertGreater(float(row["hi"]), float(row["delta"]))

    def test_switching_and_narrowing(self):
        daily = [
            r
            for r in table("other_openings_daily")
            if r["cut"] == "0" and "2026-09-07" <= r["date"] <= "2026-12-03"
        ]
        self.assertEqual(len(daily), 60)
        self.assertEqual(sum(int(r["n"]) for r in daily), 12301)
        for metric, rate in (("switch", 63.84), ("narrow", 44.70)):
            row = one("other_openings", stage="autumn", threshold="0", metric=metric)
            own = fmean(float(r[metric]) for r in daily)
            other = fmean(float(r[metric + "_other"]) for r in daily)
            self.assertEqual(round(100 * own, 2), rate)
            self.assertAlmostEqual(own - other, float(row["est"]), places=9)

    def test_forecast_timing_and_loss(self):
        for r in table("fit_calendar"):
            self.assertLess(r["train_end"], r["first"])
            self.assertLessEqual(r["latest_outcome"], r["first"])
        daily = [
            r
            for r in table("forecast_daily")
            if r["scheme"] == "clean" and "2026-09-07" <= r["date"] <= "2026-12-03"
        ]
        self.assertEqual(len(daily), 59)
        baseline = fmean(float(r["loss_auction"]) for r in daily)
        combined = fmean(float(r["loss_both"]) for r in daily)
        row = one(
            "forecast_scores",
            scheme="clean",
            period="autumn",
            benchmark="auction",
            competitor="both",
        )
        self.assertAlmostEqual(
            100 * (1 - combined / baseline), float(row["gain_pct"]), places=7
        )

    def test_nse_benchmark(self):
        dates = table("published_baseline")
        slopes = [float(r["slope"]) for r in dates]
        self.assertEqual((len(dates), sum(int(r["n"]) for r in dates)), (25, 5218))
        self.assertEqual(sum(s < 0 for s in slopes), 24)
        self.assertEqual((round(fmean(slopes), 3), round(median(slopes), 3)), (-0.325, -0.319))


if __name__ == "__main__":
    unittest.main()
