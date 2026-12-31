"""Fit the models each week and score their predictions against both opening prices."""

from .closing_gaps import ci, np, pd, sample, save
from .paths import INTERMEDIATE


def fit(training, test, cols):
    # Give each date the same total weight, even if the auction roster changes.
    w = 1 / training.groupby("date").date.transform("size").to_numpy()

    def mat(df):
        return np.column_stack([np.ones(len(df))] + [df[c].values for c in cols])

    X = mat(training)
    Z = mat(test)
    beta = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (training.mid.values * w))
    return Z @ beta


def score(h, scheme, start, end, rule="expanding", auction=False):
    z = h[(h.date >= start) & (h.date < end)].copy()
    sets = [("intercept", []), ("gap", ["g"])]
    if auction:
        sets += [("auction", ["a"]), ("both", ["a", "g"])]
    log = []
    rows = []
    daily = []
    for week, x in z.groupby(z.date.dt.to_period("W-SUN")):
        d = x.date.min()
        # At the first close of the week, that morning's opening prices are already known.
        r = h[(h.date < d) & (h.next_date <= d)].copy()
        if rule == "60":
            r = r[r.date.isin(r.date.drop_duplicates().nlargest(60))]
        assert r.next_date.max() <= d and r.date.max() < d and r.date.nunique() >= 10
        log.append(
            dict(
                scheme=scheme,
                first=d,
                last=x.date.max(),
                train_start=r.date.min(),
                train_end=r.date.max(),
                latest_outcome=r.next_date.max(),
                train_n=len(r),
                train_days=r.date.nunique(),
            )
        )
        for tag, cols in sets:
            z.loc[x.index, tag] = fit(r, x, cols)
    z["zero"] = 0.0
    z["equal"] = 0.5 * z.g
    for tag in [k for k, _ in sets] + ["zero", "equal"]:
        z["loss_" + tag] = ((z.yn - z[tag]) ** 2 + (z.yb - z[tag]) ** 2) / 2
    for label, q in [("all", z)] + [(st, t) for st, t in z.groupby("state") if len(t) < len(z)]:
        means = q.groupby("date")[[c for c in q if c.startswith("loss_")]].mean()
        if label == "all":
            daily.append(means.assign(scheme=scheme).reset_index())
        for b, c in [("intercept", "gap"), ("zero", "gap"), ("zero", "equal")] + (
            [("auction", "both"), ("zero", "auction")] if auction else []
        ):
            base = means["loss_" + b]
            other = means["loss_" + c]
            gain = base - other
            # Both calls reuse the same date draws so the two losses stay paired.
            draws = 100 * sample(gain) / sample(base)
            rows.append(
                dict(
                    scheme=scheme,
                    period=label,
                    first=q.date.min(),
                    last=q.date.max(),
                    n=len(q),
                    dates=len(gain),
                    benchmark=b,
                    competitor=c,
                    base_rmse=base.mean() ** 0.5,
                    new_rmse=other.mean() ** 0.5,
                    gain_pct=gain.mean() / base.mean() * 100,
                    low=np.quantile(draws, 0.025),
                    high=np.quantile(draws, 0.975),
                    days_won=(gain > 0).sum(),
                    **ci(gain),
                )
            )
    return rows, log, daily


def run(p):
    y = p.loc[p.rule.eq("use")].copy()
    f = y.loc[y.cohort].copy()
    # Require ten earlier observations for the same ISIN in the previous 20 sessions.
    z = y[y.active].copy()
    hist = p.groupby("ISIN").t.transform(lambda t: t.rolling(11).min())
    z = z[(z.t - hist.loc[z.index]) <= 20].copy()
    assert z.t.notna().all()
    out = []
    estimates = []
    dates = []

    def add(*args, **kw):
        a, b, c = score(*args, **kw)
        out.extend(a)
        estimates.extend(b)
        dates.extend(c)

    for rule in ["expanding", "60"]:
        add(f, "cohort_history_" + rule, "2024-10-01", "2027-01-01", rule)
    for mode in ["clean", "reconstructed", "filed"]:
        q = z.copy()
        if mode == "clean":
            q = q[~q.bad]
        if mode == "reconstructed":
            q["a"] = q.a_correct
        add(q, mode, "2026-08-17", "2027-01-01", auction=True)
    # The original 42-date run keeps its historical label in the saved tables.
    add(z[~z.bad], "primary", "2026-10-01", "2026-12-07", auction=True)
    t = pd.DataFrame(out)
    save(t, "forecast_scores")
    save(estimates, "fit_calendar")
    save(pd.concat(dates), "forecast_daily")
    print(
        t.query(
            "(scheme in ['primary','clean'] and benchmark=='auction') or (scheme=='cohort_history_60' and benchmark=='intercept')"
        )[["scheme", "period", "n", "dates", "gain_pct", "low", "high"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(pd.read_parquet(INTERMEDIATE / "subset.parquet"))
