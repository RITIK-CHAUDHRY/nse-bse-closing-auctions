"""Compare each closing price with both opening prices on the next trading day."""

from .closing_gaps import EPS, A, ci, contrast, np, pd, save, window
from .paths import INTERMEDIATE


def daily(q):
    k = q.copy()
    k["smaller_return"] = k.maen.lt(k.maeb)
    k["adv"] = k.close_sqd_b - k.close_sqd_n
    k["mae_adv"] = k.maeb - k.maen
    k["winhalf"] = np.where(
        ((k.mid - k.g).abs() - k.mid.abs()).abs() <= EPS,
        0.5,
        k.mid.abs().lt((k.mid - k.g).abs()).astype(float),
    )
    k["shrunk"] = (k.ag2 + EPS).lt(k.abs_g).astype(float)
    k["flip"] = k.g.mul(k.next_opengap).lt(0).astype(float)
    k["overshoot"] = k.flip.eq(1) & k.ag2.gt(k.abs_g + EPS)
    k["shrink_bp"] = k.abs_g - k.ag2
    k["vw_abs_adv"] = (k.vwret - k.g).abs() - k.vwret.abs()
    k["n_close_vs_n_open"] = k.yn**2
    k["b_close_vs_n_open"] = (k.yn - k.g) ** 2
    k["n_close_vs_b_open"] = k.yb**2
    k["b_close_vs_b_open"] = k.rb**2
    k["n_close_vs_vw"] = k.vwret**2
    k["b_close_vs_vw"] = (k.vwret - k.g) ** 2
    u = k.groupby("date")
    result = u[
        [
            "shrunk",
            "flip",
            "overshoot",
            "shrink_bp",
            "close_sqd_n",
            "close_sqd_b",
            "adv",
            "mae_adv",
            "maen",
            "maeb",
            "winhalf",
            "vw_diff",
            "vw_abs_adv",
            "n_open_diff",
            "b_open_diff",
            "n_close_vs_n_open",
            "b_close_vs_n_open",
            "n_close_vs_b_open",
            "b_close_vs_b_open",
            "n_close_vs_vw",
            "b_close_vs_vw",
        ]
    ].mean()
    result["n"] = u.size()
    result["median_close"] = u.abs_g.median()
    result["median_next"] = u.ag2.median()
    result["n_vwap"] = u.vwret.count()
    for name, target in [
        ("n_correct", k.yn),
        ("b_correct", -k.rb),
        ("persistence", k.next_opengap),
    ]:
        dx = k.g - u.g.transform("mean")
        dy = target - target.groupby(k.date).transform("mean")
        result[name] = (dx * dy).groupby(k.date).sum() / (dx**2).groupby(k.date).sum()
    result["total_correct"] = result.n_correct + result.b_correct
    assert np.allclose(result.total_correct, 1 - result.persistence, equal_nan=True)
    assert np.allclose(result.adv, (result.b_open_diff + result.n_open_diff) / 2)
    result.loc[result.n < 10, ["n_correct", "b_correct", "total_correct", "persistence"]] = (
        np.nan
    )
    return result


def split(k):
    return [("pre_all", k.loc[k.index < A]), ("pre60", k.loc[k.index < A].tail(60)), *window(k)]


def run(p):
    y = p[p.rule.eq("use")].copy()
    fixed = y[y.cohort].copy()
    tests = {
        "cohort": fixed,
        "daily_roster": y[(y.date >= A) & y.active],
        "preexisting": fixed[
            fixed.Bid.isin(p.groupby("Bid").size().loc[lambda z: z == 617].index)
        ],
        "drop_large_returns": fixed[fixed.yn.abs().le(500) & fixed.rb.abs().le(500)],
        "high_activity_BSE": fixed[fixed.Btrades >= 1000],
        "without_nov4": fixed[fixed.date != "2026-11-04"],
        "without_extreme_gaps": fixed[fixed.abs_g <= 100],
        "weekdays": fixed[(fixed.date.dt.weekday < 5) & (fixed.next_date.dt.weekday < 5)],
    }
    for s in [10, 25, 50]:
        tests["gap_ge_" + str(s)] = fixed[fixed.abs_g >= s]
    summary = []
    full = []
    costs = []
    for label, h in tests.items():
        d = daily(h)
        if label == "cohort":
            save(d.reset_index(), "overnight_daily")
        for name, b in split(d):
            # A day with identical gaps still counts for narrowing, but has no fitted slope.
            if not len(b):
                continue
            r = dict(
                sample=label,
                period=name,
                dates=len(b),
                n=int(b.n.sum()),
                slope_dates=b.persistence.count(),
                vw_n=int(b.n_vwap.sum()),
            )
            for key in [
                "median_close",
                "median_next",
                "shrunk",
                "flip",
                "overshoot",
                "shrink_bp",
                "n_correct",
                "b_correct",
                "persistence",
                "total_correct",
                "maen",
                "maeb",
                "adv",
                "mae_adv",
                "winhalf",
                "vw_diff",
                "vw_abs_adv",
                "n_open_diff",
                "b_open_diff",
            ]:
                v = b[key].dropna()
                r[key] = v.mean()
                if len(v) > 4 and (
                    label == "cohort"
                    or (
                        label.startswith("gap_ge_")
                        and key in ["shrunk", "persistence", "adv", "mae_adv"]
                    )
                ):
                    full.append(
                        dict(sample=label, period=name, outcome=key, days=len(v), **ci(v))
                    )
            r["rmse_n"] = b.close_sqd_n.mean() ** 0.5
            r["rmse_b"] = b.close_sqd_b.mean() ** 0.5
            summary.append(r)
            if label == "cohort":
                for target, field in [
                    ("both", "adv"),
                    ("n_open", "n_open_diff"),
                    ("b_open", "b_open_diff"),
                    ("vw", "vw_diff"),
                ]:
                    a = "close_sqd_n" if target == "both" else "n_close_vs_" + target
                    c = "close_sqd_b" if target == "both" else "b_close_vs_" + target
                    costs.append(
                        dict(
                            period=name,
                            target=target,
                            NSE_RMSE=b[a].mean() ** 0.5,
                            BSE_RMSE=b[c].mean() ** 0.5,
                            **ci(b[field]),
                        )
                    )
    save(summary, "overnight_summary")
    save(full, "overnight_ci")
    save(costs, "venue_comparison")
    # Keep the launch cohort fixed when comparing overnight outcomes across periods.
    w = daily(fixed)
    changes = []
    for k, g in window(w):
        for col in [
            "median_close",
            "median_next",
            "shrunk",
            "flip",
            "overshoot",
            "persistence",
            "n_correct",
            "b_correct",
            "mae_adv",
            "adv",
            "winhalf",
        ]:
            changes.append(
                dict(
                    period=k,
                    metric=col,
                    **contrast(w.loc[w.index < A, col].tail(len(g)), g[col]),
                )
            )
    save(changes, "overnight_changes")
    print(
        pd.DataFrame(summary)
        .query("sample in ['cohort','gap_ge_25']")[
            [
                "sample",
                "period",
                "dates",
                "n",
                "median_close",
                "median_next",
                "shrunk",
                "flip",
                "n_correct",
                "b_correct",
                "persistence",
                "rmse_n",
                "rmse_b",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(pd.read_parquet(INTERMEDIATE / "subset.parquet"))
