"""Measure the gap for each trading day, then compare averages across periods."""

from functools import lru_cache

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .panel import save
from .paths import INTERMEDIATE

# If prices swap exchanges exactly, rounding the logs can still leave a tiny difference.
EPS = 1e-8
A = pd.Timestamp("2026-08-03")
S = pd.Timestamp("2026-09-07")
D = pd.Timestamp("2026-12-07")


@lru_cache(maxsize=96)
def ix(n, L, stream):
    # Wrap blocks at the end of the window and trim the last block to restore n dates.
    rng = np.random.default_rng(51608 + 7 * n + L + stream * 180000)
    i = rng.integers(n, size=(10000, (n + L - 1) // L, 1))
    return ((i + np.arange(L)) % n).reshape(10000, -1)[:, :n].astype("int16")


def sample(x, L=5, stream=0):
    x = np.asarray(x, dtype=float)
    assert np.isfinite(x).all() and len(x) > 0
    return x[ix(len(x), L, stream)].mean(axis=1)


def ci(x, L=5):
    v = sample(x, L)
    return dict(est=np.mean(x), lo=np.quantile(v, 0.025), hi=np.quantile(v, 0.975))


def contrast(pre, post, L=5):
    # Separate streams give each window its own draws, even when their lengths match.
    v = sample(post, L, 1) - sample(pre, L, 0)
    return dict(
        n_pre=len(pre),
        n_post=len(post),
        pre=np.mean(pre),
        post=np.mean(post),
        delta=np.mean(post) - np.mean(pre),
        lo=np.quantile(v, 0.025),
        hi=np.quantile(v, 0.975),
    )


def reg(y, x):
    z = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit(
        cov_type="HAC", cov_kwds={"maxlags": 4, "use_correction": True}, use_t=True
    )
    return dict(
        slope=z.params[1],
        hac_low=z.conf_int()[1, 0],
        hac_high=z.conf_int()[1, 1],
        p=z.pvalues[1],
    )


def window(v):
    return [
        ("launch", v.loc[(v.index >= A) & (v.index < S)]),
        ("autumn", v.loc[(v.index >= S) & (v.index < D)]),
        ("dec", v.loc[v.index >= D]),
    ]


def load():
    f = pd.read_parquet(INTERMEDIATE / "panel.parquet")
    assert not f.duplicated(["Bid", "date"]).any()
    return f


def targets(f):
    # An adjacent row for a stock can skip a session. Check the exchange calendar below.
    p = f[f.cohort | f.Bid.isin(f.loc[f.active, "Bid"])].sort_values(["Bid", "t"]).copy()
    cols = "date t ISIN Nid No Bo Nprev Bprev ex state vwap vw_ok opengap".split()
    p = p.join(p.groupby("Bid")[cols].shift(-1).add_prefix("next_"))
    p["adjust"] = (p.next_Nprev - p.Nc).abs().gt(0.011) | (p.next_Bprev - p.Bc).abs().gt(0.011)
    p["rule"] = np.select(
        [
            p.t == f.t.max(),
            p.next_t.ne(p.t + 1),
            p.next_ISIN.ne(p.ISIN) | p.Nid.ne(p.next_Nid),
            p.next_state.ne(p.state),
            p.next_ex.eq(True),
            p.adjust,
        ],
        [
            "no later date",
            "missing next pair",
            "identifier change",
            "rule boundary",
            "ex-date",
            "adjustment",
        ],
        "use",
    )
    save(
        p[p.cohort].groupby(["state", "rule"]).size().reset_index(name="rows"), "overnight_flow"
    )
    p["yn"] = 1e4 * np.log(p.next_No / p.Nc)
    p["yb"] = 1e4 * np.log(p.next_Bo / p.Nc)
    p["mid"] = (p.yn + p.yb) / 2
    p["rb"] = p.yb - p.g
    p["vwret"] = 1e4 * np.log(p.next_vwap / p.Nc).where(p.next_vw_ok.eq(True))
    p["close_sqd_n"] = (p.yn**2 + p.yb**2) / 2
    p["close_sqd_b"] = ((p.yn - p.g) ** 2 + p.rb**2) / 2
    p["maen"] = (p.yn.abs() + p.yb.abs()) / 2
    p["maeb"] = ((p.yn - p.g).abs() + p.rb.abs()) / 2
    p["n_open_diff"] = (p.yn - p.g) ** 2 - p.yn**2
    p["b_open_diff"] = p.rb**2 - p.yb**2
    p["vw_diff"] = (p.vwret - p.g) ** 2 - p.vwret**2
    p["ag2"] = p.next_opengap.abs()
    p["shrunk"] = (p.ag2 + EPS).lt(p.abs_g)
    p["flip"] = p.g.mul(p.next_opengap).lt(0)
    p["activity"] = p["turn"] / p.groupby("Bid")["turn"].transform(
        lambda z: z.shift().rolling(20, min_periods=10).median()
    )
    p["adjacent20"] = p.t - p.groupby("Bid").t.shift(20)
    p.loc[p.adjacent20.ne(20), "activity"] = np.nan
    return p


def description(f, p):
    x = p[p.cohort].copy()
    launch = x[x.date == A].set_index("Bid")
    by = x.groupby("Bid")
    profile = by.agg(
        first=("date", "min"),
        last=("date", "max"),
        n=("date", "size"),
        identifiers=("ISIN", "nunique"),
        symbols=("Nsym", "nunique"),
        cas=("active", "sum"),
    )
    profile["launch_name"] = launch.Nsym
    save(profile.reset_index(), "cohort_coverage")
    x["strict"] = x.Bid.isin(profile[profile.n == f.date.nunique()].index)
    x["same_id"] = x.ISIN == x.Bid.map(launch.ISIN)
    x["gt25"] = x.abs_g.ge(25)
    d = x.groupby("date").agg(
        n=("Bid", "size"),
        median=("abs_g", "median"),
        mean=("abs_g", "mean"),
        open=("abs_open", "median"),
        signed=("g", "median"),
        large=("gt25", "mean"),
        active=("active", "sum"),
        market=("ret", "median"),
        share=("share", "median"),
        state=("state", "first"),
    )
    d["q90"] = x.groupby("date").abs_g.quantile(0.9)
    d["close_minus_open"] = d["median"] - d.open
    d["trades"] = x.groupby("date").Btrades.median()
    for key, sel in {
        "constant_names": x.strict,
        "same_launch_ISIN": x.same_id,
        "actual_member_after": x.active | (x.date < A),
        "at_least_100": x.Nc >= 100,
        "at_least_1000_BSE_trades": x.Btrades >= 1000,
        "exclude_exdate": ~x.ex,
        "except_Nov4": x.date.ne("2026-11-04"),
    }.items():
        d[key] = x[sel].groupby("date").abs_g.median()
    d["updated_roster"] = p[p.active | ((p.date < A) & p.cohort)].groupby("date").abs_g.median()
    save(d.reset_index(), "dispersion_daily")
    pre = d.loc[d.index < A]
    med = d["median"]
    rows = []
    for k, post in window(d):
        # Match the number of sessions and keep the last pre-launch date fixed.
        base = pre.tail(len(post))
        for it in [
            "median",
            "mean",
            "open",
            "signed",
            "q90",
            "close_minus_open",
            "large",
            "share",
            "constant_names",
            "same_launch_ISIN",
            "at_least_100",
            "at_least_1000_BSE_trades",
            "exclude_exdate",
            "except_Nov4",
            "actual_member_after",
            "updated_roster",
            "shock_screen",
            "weekday",
            "skip_first5",
        ]:
            b = base
            h = post
            v = it
            if it == "shock_screen":
                b = b.drop(b.market.abs().nlargest(3).index)
                h = h.drop(h.market.abs().nlargest(3).index)
                v = "median"
            if it == "weekday":
                b = b[b.index.weekday < 5]
                h = h[h.index.weekday < 5]
                v = "median"
            if it == "skip_first5":
                h = h.iloc[5:]
                v = "median"
            for L in [1, 5, 10] if it == "median" else [5]:
                rows.append(
                    dict(
                        stage=k,
                        metric=it,
                        block=L,
                        first_pre=b.index.min(),
                        last_pre=b.index.max(),
                        first=h.index.min(),
                        last=h.index.max(),
                        **contrast(b[v].dropna(), h[v].dropna(), L),
                    )
                )
    save(rows, "dispersion_tests")
    # The 61-session placebo leaves the same 25-session gap as the main comparison.
    placebo = []
    pb = []
    for n, gap in [(15, 0), (25, 0), (61, 25)]:
        u = pre["median"].values
        diffs = []
        for j in range(n, len(u) - gap - n + 1):
            val = u[j + gap : j + gap + n].mean() - u[j - n : j].mean()
            diffs.append(val)
            pb.append(dict(n=n, skip=gap, cutoff=pre.index[j], delta=val))
        obs = med.iloc[len(u) + gap : len(u) + gap + n].mean() - u[-n:].mean()
        placebo.append(
            dict(
                n=n,
                skip=gap,
                eligible=len(diffs),
                max_pre=max(diffs),
                min_pre=min(diffs),
                q975=np.quantile(diffs, 0.975),
                obs=obs,
                at_least_obs=np.sum(np.array(diffs) >= obs),
            )
        )
    save(placebo, "placebo_summary")
    save(pb, "placebos")
    aug = []
    for y in [2024, 2025, 2026]:
        ind = np.flatnonzero(
            (d.index.year == y) & (d.index.month == 8) & (d.index.weekday == 0)
        )[0]
        u = med.iloc[ind - 15 : ind]
        v = med.iloc[ind : ind + 15]
        aug.append(dict(cutoff=v.index[0], **contrast(u, v)))
    save(aug, "august_placebos")
    # Allow a level change at each rule date, with a common trend and weekday effects.
    work = d.copy()
    work["constant"] = 1.0
    work["time"] = np.arange(len(d)) / 100
    for name, ds in [("launch", A), ("autumn", S), ("dec", D)]:
        work[name] = (d.index >= ds).astype(float)
    controls = pd.get_dummies(
        d.index.weekday, prefix="weekday", drop_first=True, dtype=float
    ).set_axis(d.index)
    X = work[["constant", "time", "launch", "autumn", "dec"]].join(controls)
    co = []
    for name in ["median", "open"]:
        for lag in [4, 10, 20]:
            m = sm.OLS(work[name], X).fit(
                cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": True}, use_t=True
            )
            for label, cond in [
                ("launch", "launch=0"),
                ("autumn", "launch+autumn=0"),
                ("dec", "launch+autumn+dec=0"),
            ]:
                r = m.t_test(cond)
                co.append(
                    dict(
                        series=name,
                        lag=lag,
                        period=label,
                        level=r.effect.item(),
                        lower=r.conf_int()[0, 0],
                        upper=r.conf_int()[0, 1],
                    )
                )
    save(co, "trend_models")
    print(
        pd.DataFrame(rows)
        .query('metric=="median" and block==5')
        .round(4)
        .to_string(index=False)
    )
    print(pd.DataFrame(placebo).round(4).to_string(index=False))
    return d
