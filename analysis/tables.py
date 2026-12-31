"""Format the three paper tables from the unrounded estimates."""

import csv

from .paths import TABLES


def write_table(number, header, rows):
    TABLES.mkdir(parents=True, exist_ok=True)
    with (TABLES / f"Table{number}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def select(path, **criteria):
    with path.open(encoding="utf-8", newline="") as stream:
        matches = [
            row
            for row in csv.DictReader(stream)
            if all(row[field] == value for field, value in criteria.items())
        ]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria} in {path.name}, found {len(matches)}")
    return matches[0]


def closing_gaps(source):
    rows = []
    for metric, label in [
        ("median", "Median closing gap"),
        ("mean", "Mean closing gap"),
        ("q90", "90th percentile at close"),
        ("large", "At least 25 bp (%)"),
        ("open", "Median opening gap"),
    ]:
        row = select(source, stage="autumn", metric=metric, block="5")
        scale = 100 if metric == "large" else 1
        before, after, change, lo, hi = [
            float(row[k]) * scale for k in ("pre", "post", "delta", "lo", "hi")
        ]
        rows.append(
            [label, f"{before:.2f}", f"{after:.2f}", f"{change:.2f}", f"[{lo:.2f}, {hi:.2f}]"]
        )
    write_table(1, ["Daily statistic", "Before", "After", "Change", "95% interval"], rows)


def opening_errors(source):
    rows = []
    for target, label in [
        ("n_open", "NSE opening"),
        ("b_open", "BSE opening"),
        ("both", "Both openings"),
        ("vw", "Next session VWAP"),
    ]:
        row = select(source, period="autumn", target=target)
        nse, bse, gap, lo, hi = [
            float(row[k]) for k in ("NSE_RMSE", "BSE_RMSE", "est", "lo", "hi")
        ]
        rows.append([label, f"{nse:.2f}", f"{bse:.2f}", f"{gap:.0f}", f"[{lo:.0f}, {hi:.0f}]"])
    write_table(2, ["Target", "NSE close", "BSE close", "MSE gap", "95% interval"], rows)


def forecasts(source):
    rows = []
    for period, base, new, label in [
        ("autumn", "intercept", "gap", "Constant to gap"),
        ("autumn", "zero", "gap", "Zero to gap"),
        ("autumn", "zero", "auction", "Zero to auction"),
        ("autumn", "auction", "both", "Auction to both"),
        ("all", "auction", "both", "Auction to both (90)"),
    ]:
        row = select(source, scheme="clean", period=period, benchmark=base, competitor=new)
        first, second, gain, lo, hi = [
            float(row[k]) for k in ("base_rmse", "new_rmse", "gain_pct", "low", "high")
        ]
        rows.append(
            [label, f"{first:.3f}", f"{second:.3f}", f"{gain:.3f}", f"[{lo:.3f}, {hi:.3f}]"]
        )
    write_table(3, ["Model comparison", "Base", "New", "Gain (%)", "95% interval"], rows)
