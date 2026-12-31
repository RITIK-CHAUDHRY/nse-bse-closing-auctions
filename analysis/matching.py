"""Match launch stocks to other shares and compare gaps around each rule change."""

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from statsmodels.stats.multitest import multipletests

from .closing_gaps import A, D, S, contrast, load, np, pd, reg, save, window
from .paths import INTERMEDIATE, R


def run(f, p, d):
    fixed = p[p.cohort].copy()
    f = f.copy()
    f["ret"] = f.ret.mask(f.ex)
    pre = f[(f.date >= "2026-01-01") & (f.date < "2026-05-01")]
    b = pre.groupby("Bid").agg(
        name=("Nsym", "last"),
        n=("t", "size"),
        turn=("turn", "median"),
        price=("Nc", "median"),
        share=("share", "median"),
        spread=("abs_g", "median"),
        vol=("ret", "std"),
        opening=("abs_open", "median"),
    )
    b = b[b.n >= 0.90 * pre.date.nunique()].copy()
    b["log_turn"] = np.log(b.turn)
    b["log_price"] = np.log(b.price)
    b["logit_share"] = np.log(b.share / (1 - b.share))
    b["log_gap"] = np.log1p(b.spread)
    treat = b[b.index.isin(fixed.Bid)]
    ctrl = b[~b.index.isin(f.loc[f.active, "Bid"])]
    cols = ["log_turn", "log_price", "logit_share", "log_gap"]
    sd = b[cols].std()
    dist = cdist(treat[cols] / sd, ctrl[cols] / sd)
    balance = []
    effects = []
    links = []
    trend = []
    dailies = []
    for cutoff in [0.30, 0.50, 0.75, 1.0]:
        # Leaving a stock unmatched costs more than any valid match and less than
        # a match beyond the cutoff. Each control can appear only once.
        costs = np.column_stack(
            [np.where(dist <= cutoff, dist, 1e6), np.full((len(treat), len(treat)), 1000.0)]
        )
        left, right = linear_sum_assignment(costs)
        take = right < len(ctrl)
        treated_match = treat.iloc[left[take]]
        r = ctrl.iloc[right[take]]
        print(
            "Caliper",
            cutoff,
            len(treated_match),
            "of",
            len(treat),
            "eligible, controls",
            len(ctrl),
        )
        if len(treated_match) < 5:
            continue
        a = pd.DataFrame(
            {
                "treated": treated_match.index,
                "control": r.index,
                "name": treated_match.name.values,
                "match": r.name.values,
                "dist": dist[left[take], right[take]],
                "limit": cutoff,
            }
        )
        assert a.control.is_unique and a.dist.max() <= cutoff
        links.append(a)
        for col in cols + ["vol", "opening"]:
            scale = np.sqrt((treat[col].var() + ctrl[col].var()) / 2)
            balance.append(
                dict(
                    limit=cutoff,
                    n=len(treated_match),
                    field=col,
                    eligible=len(treat),
                    pool=len(ctrl),
                    before=(treat[col].mean() - ctrl[col].mean()) / scale,
                    after=(treated_match[col].mean() - r[col].mean()) / scale,
                    treated=treated_match[col].mean(),
                    control=r[col].mean(),
                )
            )
        y = f[f.Bid.isin(set(treated_match.index) | set(r.index))][
            ["Bid", "date", "abs_g", "abs_open"]
        ]
        m = a.merge(y, left_on="treated", right_on="Bid").merge(
            y, left_on=["control", "date"], right_on=["Bid", "date"], suffixes=("_t", "_c")
        )
        for v in ["abs_g", "abs_open"]:
            u = m.groupby("date")[[v + "_t", v + "_c"]].median()
            u.columns = ["treated", "control"]
            u["pairs"] = m.groupby("date").size()
            u["spread"] = u.treated - u.control
            dailies.append(u.assign(limit=cutoff, metric=v).reset_index())
            prev = u.loc[u.index < A].tail(61)
            trend.append(dict(limit=cutoff, metric=v, **reg(prev.spread, np.arange(len(prev)))))
            for label, e in window(u):
                h = prev.tail(len(e))
                effects.append(
                    dict(
                        limit=cutoff,
                        sample=len(a),
                        metric=v,
                        stage=label,
                        mean_pairs=e.pairs.mean(),
                        t0=h.treated.mean(),
                        c0=h.control.mean(),
                        t1=e.treated.mean(),
                        c1=e.control.mean(),
                        **contrast(h.spread, e.spread),
                    )
                )
            for dt in ["2026-06-01", "2026-07-01"]:
                h = u.loc[u.index < dt].tail(20)
                e = u.loc[u.index >= dt].head(20)
                effects.append(
                    dict(
                        limit=cutoff,
                        sample=len(a),
                        metric=v,
                        stage=dt,
                        mean_pairs=e.pairs.mean(),
                        t0=h.treated.mean(),
                        c0=h.control.mean(),
                        t1=e.treated.mean(),
                        c1=e.control.mean(),
                        **contrast(h.spread, e.spread),
                    )
                )
    for name, q in [
        ("match_balance", balance),
        ("match_changes", effects),
        ("match_trends", trend),
        ("matched_names", pd.concat(links)),
        ("matched_daily", pd.concat(dailies)),
    ]:
        save(q, name)
    # Only the activity group can change daily. The other groups use January to April.
    rows = []
    stats = []
    for c in ["turn", "share", "vol", "activity"]:
        z = fixed.loc[fixed.Bid.isin(treat.index)].copy()
        if c == "activity":
            z = z[z.activity.notna()].copy()
            z["bin"] = np.select(
                [z.activity < 0.75, z.activity > 1.5], ["low", "high"], "medium"
            )
        else:
            label = pd.qcut(treat[c].rank(method="first"), 3, labels=["low", "medium", "high"])
            z["bin"] = z.Bid.map(label)
        v = z.groupby(["date", "bin"], observed=True).abs_g.median().unstack()
        v["hi_lo"] = v.high - v.low
        for k, post in window(v):
            base = v[v.index < A].tail(len(post))
            for col in v:
                b = base[col].dropna()
                h = post[col].dropna()
                rows.append(dict(group=c, category=col, stage=k, **contrast(b, h)))
                if col == "hi_lo":
                    j = pd.concat([b, h])
                    stats.append(dict(group=c, stage=k, **reg(j, j.index >= A)))
    st = pd.DataFrame(stats)
    st["holm_p"] = multipletests(st.p, method="holm")[1]
    save(rows, "subgroups")
    save(st, "subgroup_tests")
    # Compare the same number of sessions on either side of each rule change.
    cuts = []
    for dt in [A, S, D]:
        for window_size in [10, 15, 18]:
            for metric in ["median", "open", "close_minus_open"]:
                v = d[metric]
                x = v[v.index < dt].tail(window_size)
                y = v[v.index >= dt].head(window_size)
                cuts.append(
                    dict(cutoff=dt, window=window_size, metric=metric, **contrast(x, y))
                )
    save(cuts, "rule_windows")


if __name__ == "__main__":
    run(
        load(),
        pd.read_parquet(INTERMEDIATE / "subset.parquet"),
        pd.read_csv(R / "dispersion_daily.csv", parse_dates=["date"]).set_index("date"),
    )
