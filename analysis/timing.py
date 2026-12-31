"""Check how ties and repeated prices affect switching and narrowing rates."""

import numpy as np
import pandas as pd

from .panel import save
from .paths import INTERMEDIATE


def run():
    u = pd.read_parquet(INTERMEDIATE / "subset.parquet")
    u = u.loc[u.cohort & u.rule.eq("use")].copy()
    u["tie"] = (u.ag2 - u.abs_g).abs() <= 1e-8
    u["strict"] = u.g.ne(0) & u.next_opengap.ne(0)
    u["no_repeat"] = (
        u.strict
        & u.next_No.ne(u.Nc)
        & u.next_Bo.ne(u.Bc)
        & u.next_No.ne(u.Bc)
        & u.next_Bo.ne(u.Nc)
    )
    u["period"] = np.where(u.state == "pre", u.date.dt.strftime("%Y-%m"), u.state)
    records = []
    for name, x in [
        ("all", u),
        ("neither_gap_zero", u[u.strict]),
        ("neither_open_repeats_a_close", u[u.no_repeat]),
    ]:
        d = x.groupby("date").agg(
            state=("state", "first"),
            n=("Bid", "size"),
            month=("period", "first"),
            flip=("flip", "mean"),
            narrow=("shrunk", "mean"),
            tie=("tie", "sum"),
        )
        for key, v in d.groupby("month", sort=False):
            records.append(
                dict(
                    sample=name,
                    period=key,
                    first=v.index.min(),
                    last=v.index.max(),
                    dates=len(v),
                    n=v.n.sum(),
                    switch_rate=v.flip.mean(),
                    shrink_rate=v.narrow.mean(),
                    ties=v.tie.sum(),
                )
            )
        v = d.loc[d.state == "pre"].tail(60)
        records.append(
            dict(
                sample=name,
                period="pre60",
                first=v.index.min(),
                last=v.index.max(),
                dates=len(v),
                n=v.n.sum(),
                switch_rate=v.flip.mean(),
                shrink_rate=v.narrow.mean(),
                ties=v.tie.sum(),
            )
        )
    save(records, "timing_checks")
    z = pd.DataFrame(records)
    print(z[z.period.isin(["2026-04", "autumn", "pre60"])].round(5).to_string(index=False))


if __name__ == "__main__":
    run()
