"""Checks added after the first results, including the two opening-gap comparisons."""

from .closing_gaps import EPS, A, D, S, ci, contrast, np, pd, reg, save, window
from .paths import INTERMEDIATE, R


def run(p):
    x = p[p.cohort].copy()
    past = x[x.date.between("2026-01-01", "2026-04-30")].copy()
    past["vol"] = past.ret.mask(past.ex)
    c = past.groupby("Bid").agg(
        share=("share", "median"), vol=("vol", "std"), turn=("turn", "median")
    )
    # Use only January–April trading data to assign each stock to one of nine groups.
    c["stratum"] = 3 * pd.qcut(c.share, 3, labels=False) + pd.qcut(c.vol, 3, labels=False)
    x["stratum"] = x.Bid.map(c.stratum)
    assert x.stratum.notna().all()
    pre60 = x.loc[(x.rule == "use") & (x.date < A), "date"].drop_duplicates().nlargest(60)
    valid = x[(x.rule == "use") & ((x.date >= A) | x.date.isin(pre60))].copy()
    rows = []
    # Row i holds stock i's closing gap fixed. Column j supplies stock j's next opening gap.
    for date, g in valid.groupby("date"):
        a = g.g.values[:, None]
        o = g.next_opengap.values[None, :]
        strata = g.stratum.values
        ok = (strata[:, None] == strata[None, :]) & ~np.eye(len(g), dtype=bool)
        assert ok.sum(axis=1).min() > 1
        for cut in [0, 10, 25, 50]:
            take = np.abs(a[:, 0]) >= cut
            if not take.any():
                continue
            row = dict(date=date, cut=cut, n=take.sum())
            for k, mat in [
                ("narrow", np.abs(o) + EPS < np.abs(a)),
                ("switch", a * o < 0),
                ("cross_and_wider", (a * o < 0) & (np.abs(o) > np.abs(a) + EPS)),
            ]:
                # The diagonal uses each stock's own opening. Average its peers first
                # so a stock in a larger group gets no extra weight in the daily rate.
                actual = np.diag(mat)[take].mean()
                other = ((mat & ok).sum(axis=1) / ok.sum(axis=1))[take].mean()
                row[k] = actual
                row[k + "_other"] = other
                row[k + "_excess"] = actual - other
            rows.append(row)
    d = pd.DataFrame(rows)
    save(d, "other_openings_daily")
    tab = []
    for cut, g in d.groupby("cut"):
        for label, q in [("pre60", g[g.date < A].set_index("date"))] + window(
            g.set_index("date")
        ):
            for k in ["narrow", "switch", "cross_and_wider"]:
                tab.append(
                    dict(
                        stage=label,
                        threshold=cut,
                        metric=k,
                        n=q.n.sum(),
                        dates=len(q),
                        own=q[k].mean(),
                        other=q[k + "_other"].mean(),
                        **ci(q[k + "_excess"]),
                    )
                )
    save(tab, "other_openings")
    # Now keep the stock fixed and use its openings on other dates under the same rules.
    alt = []
    for st, u in valid.groupby("state"):
        aa = []
        for bid, g in u.groupby("Bid"):
            a = g.g.values[:, None]
            o = g.next_opengap.values[None, :]
            if len(g) < 2:
                continue
            ok = ~np.eye(len(g), dtype=bool)
            v = g[["date", "abs_g"]].copy()
            for k, mat in [("narrow", np.abs(o) + EPS < np.abs(a)), ("switch", a * o < 0)]:
                v[k] = np.diag(mat).astype(float)
                v[k + "_other"] = (mat & ok).sum(axis=1) / ok.sum(axis=1)
            aa.append(v)
        z = pd.concat(aa)
        for thresh in [0, 10, 25, 50]:
            y = z[z.abs_g >= thresh].groupby("date").mean()
            if len(y) < 5:
                continue
            for k in ["narrow", "switch"]:
                alt.append(
                    dict(
                        state=st,
                        threshold=thresh,
                        metric=k,
                        n_dates=len(y),
                        own=y[k].mean(),
                        other=y[k + "_other"].mean(),
                        **ci(y[k] - y[k + "_other"]),
                    )
                )
    save(alt, "same_stock_other_dates")
    # The auction itself may affect the day's high or low. Treat this split as descriptive.
    x["range_bp"] = 1e4 * np.log(x.Nhigh / x.Nlow.where(x.Nlow > 0))
    m = x.groupby("date").agg(
        typical_gap=("abs_g", "median"),
        intraday_range=("range_bp", "median"),
        turnover=("turn", "median"),
        share=("share", "median"),
    )
    v = m.loc[m.index < A, "intraday_range"].quantile(0.75)
    m["high"] = m.intraday_range >= v
    results = []
    for k, g in [("pre", m[m.index < A]), *window(m)]:
        lo = g[~g.high]
        hi = g[g.high]
        r = dict(
            state=k,
            threshold=v,
            high_days=len(hi),
            ordinary_days=len(lo),
            ordinary_gap=lo.typical_gap.mean(),
            high_gap=hi.typical_gap.mean(),
        )
        if min(len(hi), len(lo)) >= 5:
            r.update(reg(g.typical_gap, g.high))
        results.append(r)
    save(results, "high_range_days")
    # Pair the opening and closing comparisons on the same dates before resampling.
    effects = []
    for key in ["balanced", "overlap"]:
        y = pd.read_csv(R / (key + "_daily.csv"), parse_dates=["date"])
        u = y.pivot(index="date", columns="treated", values=["abs_g_median", "abs_open_median"])
        w = (
            u["abs_g_median"][1]
            - u["abs_g_median"][0]
            - u["abs_open_median"][1]
            + u["abs_open_median"][0]
        )
        for k, g in window(w):
            effects.append(
                dict(specification=key, stage=k, **contrast(w[w.index < A].tail(len(g)), g))
            )
    save(effects, "close_vs_open")
    # Recalculate the gap increase after dropping one date or one stock at a time.
    z = x.pivot(index="date", columns="Bid", values="abs_g")
    z0 = z[z.index < A].tail(61).values
    z1 = z[(z.index >= S) & (z.index < D)].values
    assert np.isfinite(z0).all() and np.isfinite(z1).all()
    loo = []
    for i, asset in enumerate(z.columns):
        loo.append(
            dict(
                unit="stock",
                drop=str(asset),
                delta=np.median(np.delete(z1, i, axis=1), axis=1).mean()
                - np.median(np.delete(z0, i, axis=1), axis=1).mean(),
            )
        )
    for k, arr in [("pre", z0), ("post", z1)]:
        for i in range(61):
            u = np.delete(z0, i, axis=0) if k == "pre" else z0
            v1 = np.delete(z1, i, axis=0) if k == "post" else z1
            loo.append(
                dict(
                    unit="date",
                    drop=k + str(i + 1),
                    delta=np.median(v1, axis=1).mean() - np.median(u, axis=1).mean(),
                )
            )
    save(loo, "leave_one_out")
    print(pd.DataFrame(loo).groupby("unit").delta.agg(["min", "max"]))
    print(
        pd.DataFrame(tab)
        .query('threshold in [0,25] and stage=="autumn"')
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run(pd.read_parquet(INTERMEDIATE / "subset.parquet"))
