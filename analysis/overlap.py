"""Give more weight to shares whose trading patterns overlap across the two groups."""

from .closing_gaps import A, contrast, load, np, pd, reg, save, sm, window


def med(q, k):
    y = q[[k, "weight"]].sort_values(k)
    return y[k].values[y.weight.cumsum().searchsorted(0.5 * y.weight.sum())]


def ess(w):
    return w.sum() ** 2 / np.sum(w**2)


def run(f, quadratic=False, raw_vol=False):
    dest = ("unfiltered_" if raw_vol else "") + ("balanced_" if quadratic else "overlap_")
    if not raw_vol:
        f = f.copy()
        f["ret"] = f.ret.mask(f.ex)

    def publish(x, name):
        save(x, dest + name)

    source = f[(f.date >= "2026-01-01") & (f.date < "2026-05-01")]
    base = source.groupby("Bid").agg(
        n=("date", "size"),
        log_turn=("turn", "median"),
        log_price=("Nc", "median"),
        log_share=("share", "median"),
        log_gap=("abs_g", "median"),
        vol=("ret", "std"),
        opening=("abs_open", "median"),
        turn_fraction=("Btrades", "median"),
    )
    base = base[base.n >= 0.9 * source.date.nunique()].copy()
    base["treated"] = base.index.isin(f.loc[f.cohort, "Bid"]).astype(int)
    base = base[(base.treated == 1) | ~base.index.isin(f.loc[f.active, "Bid"])].copy()
    base["log_turn"] = np.log(base.log_turn)
    base["log_price"] = np.log(base.log_price)
    base["log_share"] = np.log(base.log_share / (1 - base.log_share))
    base["log_gap"] = np.log1p(base.log_gap)
    base["turn_fraction"] = np.log1p(base.turn_fraction)
    cols = ["log_turn", "log_price", "log_share", "log_gap", "vol", "opening", "turn_fraction"]
    X = base[cols]
    Z = (X - X.mean()) / X.std()
    if quadratic:
        # Standardise the squared terms too, so they stay on the same scale as the levels.
        Z2 = Z.pow(2)
        Z = Z.join(((Z2 - Z2.mean()) / Z2.std()).add_suffix("_sq"))
    # logaddexp keeps the logistic loss finite for very large fitted scores.
    from scipy.optimize import minimize
    from scipy.special import expit

    m = sm.add_constant(Z).values
    y = base.treated.values

    def objective(b):
        u = m @ b
        return np.logaddexp(0, (1 - 2 * y) * u).sum(), m.T @ (expit(u) - y)

    fit = minimize(
        objective,
        np.zeros(m.shape[1]),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 2000},
    )
    assert np.max(abs(fit.jac)) < 1e-5, fit.message
    base["pr"] = expit(m @ fit.x)
    base["weight"] = np.where(base.treated == 1, 1 - base.pr, base.pr)
    tr = base[base.treated == 1]
    co = base[base.treated == 0]
    diag = []
    for g in [tr, co]:
        diag.append(
            dict(
                treated=g.treated.iloc[0],
                n=len(g),
                ess=ess(g.weight),
                max_w=g.weight.max() / g.weight.sum(),
                shares_top10=g.weight.nlargest(10).sum() / g.weight.sum(),
                above_001=(g.weight > 0.01).sum(),
            )
        )
    publish(diag, "support")
    publish(base.reset_index(), "weights")
    rows = []
    for c in cols:
        s = np.sqrt((tr[c].var() + co[c].var()) / 2)

        def wm(q):
            return np.average(q[c], weights=q.weight)

        def var(q):
            return np.average((q[c] - wm(q)) ** 2, weights=q.weight)

        rows.append(
            dict(
                variable=c,
                before=(tr[c].mean() - co[c].mean()) / s,
                after=(wm(tr) - wm(co)) / s,
                treated_var_ratio=var(tr) / var(co),
            )
        )
    assert max(abs(row["after"]) for row in rows) < 1e-6
    publish(rows, "balance")
    sub = f[f.date.ge("2026-01-01")].merge(
        base[["treated", "weight"]], left_on="Bid", right_index=True
    )
    series = []
    for (date, flag), q in sub.groupby(["date", "treated"]):
        val = dict(
            date=date,
            treated=flag,
            ess=ess(q.weight),
            coverage=q.weight.sum() / base.loc[base.treated == flag, "weight"].sum(),
        )
        for k in ["abs_g", "abs_open"]:
            val[k + "_mean"] = np.average(q[k], weights=q.weight)
            val[k + "_median"] = med(q, k)
        series.append(val)
    d = pd.DataFrame(series)
    publish(d, "daily")
    print(pd.DataFrame(diag).round(3).to_string(index=False))
    tests = []
    trends = []
    for v in ["abs_g_median", "abs_open_median", "abs_g_mean", "abs_open_mean"]:
        u = d.pivot(index="date", columns="treated", values=v)
        u["diff"] = u[1] - u[0]
        h0 = u[u.index < A].tail(61)
        trends.append(dict(metric=v, **reg(h0["diff"], np.arange(len(h0)))))
        for label, g in window(u) + [
            (d0, u[u.index >= d0].head(20)) for d0 in ["2026-06-01", "2026-07-01"]
        ]:
            h = u[u.index < min(A, g.index[0])].tail(len(g))
            tests.append(
                dict(
                    metric=v,
                    stage=label,
                    t_pre=h[1].mean(),
                    t_post=g[1].mean(),
                    c_pre=h[0].mean(),
                    c_post=g[0].mean(),
                    **contrast(h["diff"], g["diff"]),
                )
            )
    publish(tests, "effects")
    publish(trends, "trends")
    print(pd.DataFrame(tests).query("stage=='autumn'").round(3).to_string(index=False))


if __name__ == "__main__":
    data = load()
    run(data)
    run(data, True)
    run(data, False, True)
    run(data, True, True)
