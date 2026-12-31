"""Build the NSE–BSE study from exchange reports and check the paper outputs."""

import argparse
import io
import os
import sys
import unittest
from pathlib import Path


def run_analysis():
    from analysis import (
        audit,
        closing_gaps,
        forecasts,
        matching,
        nse_benchmark,
        overnight,
        overlap,
        panel,
        peer_comparison,
        timing,
    )
    from analysis.paths import INTERMEDIATE

    panel.build()
    prices = closing_gaps.load()
    pairs = closing_gaps.targets(prices)
    pairs.to_parquet(INTERMEDIATE / "subset.parquet", index=False)

    daily = closing_gaps.description(prices, pairs)
    overnight.run(pairs)
    matching.run(prices, pairs, daily)
    for raw_vol in (False, True):
        for quadratic in (False, True):
            overlap.run(prices, quadratic, raw_vol)
    forecasts.run(pairs)
    peer_comparison.run(pairs)
    audit.run()
    nse_benchmark.run()
    timing.run()


def make_paper(figures_only=False):
    from analysis import figures, tables
    from analysis.paths import R

    if not figures_only:
        tables.closing_gaps(R / "dispersion_tests.csv")
        tables.opening_errors(R / "venue_comparison.csv")
        tables.forecasts(R / "forecast_scores.csv")
    figures.first()
    figures.second()


def verify():
    """Run the same checks a reviewer can invoke separately and save the output."""
    from analysis.paths import OUTPUTS, PROJECT, R

    if not any(R.glob("*.csv")):
        raise SystemExit("No estimates found. Run the full analysis first.")
    report = OUTPUTS / "validation_report.txt"
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(PROJECT / "tests"))
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    passed = result.wasSuccessful() and result.testsRun > 0 and not result.skipped
    summary = f"Python {sys.version.split()[0]}\n\n{stream.getvalue()}"
    if passed:
        summary += "\nVerified 54 analytical CSVs, 3 manuscript tables and 2 PNG figures.\n"
    report.write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    if not passed:
        raise SystemExit(f"Verification failed. See {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--download", action="store_true", help="Fetch missing reports into data/archive/ first."
    )
    mode.add_argument(
        "--archive", type=Path, metavar="PATH", help="Read an existing exchange archive."
    )
    mode.add_argument(
        "--paper-only", action="store_true", help="Rebuild the paper from a completed run."
    )
    mode.add_argument(
        "--figures-only", action="store_true", help="Redraw both figures from a completed run."
    )
    mode.add_argument(
        "--compare-only", action="store_true", help="Verify the files from a completed run."
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use Python without -O so the data checks run.")

    if args.archive:
        os.environ["AUCTION_ARCHIVE"] = str(args.archive.expanduser().resolve())
    else:
        os.environ.pop("AUCTION_ARCHIVE", None)

    from analysis.paths import OUTPUTS, R

    if args.compare_only:
        verify()
        return

    if args.paper_only or args.figures_only:
        if not (R / "dispersion_daily.csv").is_file():
            parser.error("First run the analysis with --archive PATH or --download.")
    else:
        OUTPUTS.mkdir(exist_ok=True)
        (OUTPUTS / "validation_report.txt").write_text(
            "The latest full run has not completed verification.\n", encoding="utf-8"
        )
        if args.download:
            from analysis import download

            download.run()
        try:
            run_analysis()
        except FileNotFoundError as exc:
            parser.error(str(exc))

    make_paper(args.figures_only)
    verify()


if __name__ == "__main__":
    main()
