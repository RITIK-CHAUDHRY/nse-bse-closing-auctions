"""Independent arithmetic checks against the archived raw prices and derived tables."""

import numpy as np
import pandas as pd

from .paths import INTERMEDIATE, ROOT, R


def table(s):
    return pd.read_csv(R / (s + ".csv"))


def run():
    ledger = pd.read_csv(INTERMEDIATE / "input_ledger.csv")
    files = {a.file: ROOT / a.path for a in ledger.itertuples()}
    f = pd.read_parquet(
        INTERMEDIATE / "panel.parquet",
        columns=["date", "Bid", "ISIN", "Nc", "Bc", "No", "Bo", "cohort", "active"],
    )
    assert len(f) == 1146804 and f.active.sum() == 22034
    z = f[f.cohort].copy()
    assert len(z) == 126415 and z.Bid.nunique() == 206 and z.date.nunique() == 617
    rows = []
    # Check every matched share against both exchange files on these eight dates.
    for day in [
        "20240708",
        "20250201",
        "20260731",
        "20260803",
        "20260918",
        "20261104",
        "20261207",
        "20261231",
    ]:
        group = f[f.date == pd.Timestamp(day)].set_index("ISIN")
        assert len(group) > 0
        for v, fmt in [("NSE", "zip"), ("BSE", "csv")]:
            raw = pd.read_csv(
                files[v + "_" + day + "." + fmt],
                usecols=["ISIN", "SctySrs", "ClsPric", "OpnPric"],
            )
            if v == "NSE":
                raw = raw[raw.SctySrs == "EQ"]
            raw = raw[raw.ISIN.isin(group.index)].set_index("ISIN").loc[group.index]
            for name, k in [("ClsPric", "c"), ("OpnPric", "o")]:
                assert np.array_equal(raw[name].values, group[v[0] + k].values)
            rows.append(dict(day=day, venue=v, rows=len(group), verified_fields=len(group) * 2))
    pd.DataFrame(rows).to_csv(R / "source_checks.csv", index=False, lineterminator="\n")

    # Start again from prices, aligning each stock by its BSE code.
    def cl(field):
        return z.pivot(index="date", columns="Bid", values=field)

    gaps = 1e4 * (np.log(cl("Bc")) - np.log(cl("Nc")))
    x = gaps.loc["2026-05-06":"2026-07-31"].to_numpy()
    y = gaps.loc["2026-09-07":"2026-12-04"].to_numpy()
    assert x.shape == y.shape == (61, 206) and np.isfinite(x + y).all()
    pre, post = [np.median(np.abs(a), axis=1) for a in [x, y]]
    row = (
        table("dispersion_tests")
        .query('stage=="autumn" and block==5 and metric=="median"')
        .iloc[0]
    )
    assert abs(post.mean() - pre.mean() - row.delta) < 1e-7
    changes = np.median(abs(y), axis=0) - np.median(abs(x), axis=0)
    # Check how many stocks moved in the same direction and how much extreme days matter.
    diagnostics = {
        "per_stock_higher": int(sum(changes > 0)),
        "per_stock_n": len(changes),
        "change_q10": np.quantile(changes, 0.1),
        "change_q50": np.median(changes),
        "change_q90": np.quantile(changes, 0.9),
        "largest_pre_daily": max(pre),
        "smallest_post_daily": min(post),
        "exclude_top5_in_each": np.sort(post)[:-5].mean() - np.sort(pre)[:-5].mean(),
        "difference_of_time_medians": np.median(post) - np.median(pre),
    }
    # Keep the same stock draw across periods and the same date draw across stocks.
    rng = np.random.default_rng(129087)
    out = []
    for _ in range(50):
        ids = rng.integers(0, 206, (100, 1, 206))

        def boot(a):
            i = (rng.integers(0, 61, (100, 13, 1)) + np.arange(5)) % 61
            return np.median(abs(a[i.reshape(100, 65)[:, :61, None], ids]), axis=2).mean(axis=1)

        out.extend(boot(y) - boot(x))
    diagnostics["two_axis_lo"], diagnostics["two_axis_hi"] = np.quantile(out, [0.025, 0.975])
    pd.DataFrame([diagnostics]).to_csv(R / "breadth.csv", index=False, lineterminator="\n")
    p = pd.read_parquet(INTERMEDIATE / "subset.parquet")
    u = p[(p.cohort) & (p.state == "autumn") & (p.rule == "use")]
    assert len(u) == 12301 and u.date.nunique() == 60
    n = cl("No")
    b = cl("Bo")
    q = []
    for date, a in u.groupby("date"):
        next_day = gaps.index[gaps.index.get_loc(date) + 1]
        assert a.next_date.eq(next_day).all()
        no = n.loc[next_day, a.Bid].to_numpy()
        bo = b.loc[next_day, a.Bid].to_numpy()
        g = gaps.loc[date, a.Bid].to_numpy()
        h = 1e4 * (np.log(bo) - np.log(no))

        def fit(z):
            return np.linalg.lstsq(np.column_stack([np.ones(len(g)), g]), z, rcond=None)[0][1]

        # Cross-multiply in paise so exact ties survive this independent check.
        def scale(a):
            return np.rint(100 * a).astype("int64")

        nc, bc, nn, bb = map(scale, [a.Nc.to_numpy(), a.Bc.to_numpy(), no, bo])
        narrow = np.maximum(nn, bb) * np.minimum(nc, bc) < np.maximum(nc, bc) * np.minimum(
            nn, bb
        )
        assert np.array_equal(narrow, a.shrunk.to_numpy())
        q.append(
            [
                fit(1e4 * np.log(no / a.Nc.to_numpy())),
                fit(-1e4 * np.log(bo / a.Bc.to_numpy())),
                fit(h),
                (g * h < 0).mean(),
                narrow.mean(),
            ]
        )
    row = table("overnight_summary").query('period=="autumn" and sample=="cohort"').iloc[0]
    selftest = pd.DataFrame(
        {
            "metric": ["n_correct", "b_correct", "persistence", "flip", "shrunk"],
            "direct": np.mean(q, axis=0),
        }
    )
    selftest["analysis"] = row[selftest.metric].to_numpy(dtype=float)
    selftest["difference"] = selftest.direct - selftest.analysis
    assert selftest.difference.abs().max() < 1e-8
    selftest.to_csv(R / "arithmetic_checks.csv", index=False, lineterminator="\n")
    assert (table("fit_calendar").latest_outcome <= table("fit_calendar")["first"]).all()
    print("Verified prices", sum(r["verified_fields"] for r in rows), diagnostics)
    print(selftest.to_string(index=False))


if __name__ == "__main__":
    run()
