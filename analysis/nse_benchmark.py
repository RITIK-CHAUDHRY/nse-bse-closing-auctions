"""Recreate the published univariate NSE benchmark under its original sample definition."""

import numpy as np
import pandas as pd

from .panel import save
from .paths import INTERMEDIATE, ROOT, R


def run():
    ledger = pd.read_csv(INTERMEDIATE / "input_ledger.csv")
    paths = {x.file: ROOT / x.path for x in ledger.itertuples()}
    days = [
        d.replace("-", "")
        for d in pd.read_csv(R / "calendar.csv").date
        if "2026-08-03" <= d <= "2026-09-07"
    ]
    nse = {}
    for d in days:
        x = pd.read_csv(
            paths["NSE_" + d + ".zip"],
            usecols=["TckrSymb", "ISIN", "OpnPric", "ClsPric", "SctySrs"],
        )
        nse[d] = x[x.SctySrs.eq("EQ")].copy()
    records = []
    for d, t in zip(days, days[1:]):
        a = pd.read_csv(paths["CAS_" + d + ".csv"], thousands=",").dropna(how="all")
        a.columns = a.columns.str.strip().str.upper()
        a["SYMBOL"] = a.SYMBOL.str.strip()
        o = nse[t][["ISIN", "OpnPric"]].rename(columns={"OpnPric": "target"})
        z = a.merge(nse[d], left_on="SYMBOL", right_on="TckrSymb", validate="1:1").merge(
            o, on="ISIN", validate="1:1"
        )
        assert len(z) == len(a)
        v = np.log(z.ClsPric / z["REFERENCE PRICE"])
        y = np.log(z.target / z.ClsPric)
        slope = np.linalg.lstsq(np.column_stack([np.ones(len(z)), v]), y, rcond=None)[0][1]
        records.append(dict(origin=d, open_date=t, n=len(z), slope=slope))
    df = pd.DataFrame(records)
    assert len(df) == 25 and df.n.sum() == 5218 and (df.slope < 0).sum() == 24
    assert round(df.slope.mean(), 3) == -0.325 and round(df.slope.median(), 3) == -0.319
    save(records, "published_baseline")
    print("Baseline", df.n.sum(), df.slope.mean(), df.slope.median())


if __name__ == "__main__":
    run()
