"""Build a matched equity panel directly from the daily exchange reports."""

import hashlib
import json

import numpy as np
import pandas as pd

from .paths import INTERMEDIATE, MANIFEST, ROOT, R


def save(df, name):
    # Keep the source ledger and stock-level identifiers apart from the 54 estimates.
    stock_file = name in {"input_ledger", "cohort_coverage", "matched_names"}
    folder = INTERMEDIATE if stock_file or name.endswith("_weights") else R
    pd.DataFrame(df).to_csv(
        folder / (name + ".csv"), index=False, float_format="%.11g", lineterminator="\n"
    )


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def canonical(p):
    records = sorted(json.dumps(x, sort_keys=True) for x in json.loads(p.read_bytes()))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def inputs():
    manifest = pd.read_csv(MANIFEST)
    paths = {r.file: (ROOT / r.path, r.url, r.sha256) for r in manifest.itertuples()}
    missing = [key for key, (path, _, _) in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} input(s) in {ROOT}, including {missing[0]}. "
            "Run python reproduce.py --download or provide --archive PATH."
        )
    hashes = manifest.set_index("file").canonical_sha256
    rows = []
    for k, (p, url, expected) in sorted(paths.items()):
        sha = digest(p)
        if sha != expected and not (k.endswith(".json") and canonical(p) == hashes[k]):
            raise ValueError("Source changed: " + k)
        rows.append(
            dict(
                file=k,
                path=p.relative_to(ROOT).as_posix(),
                url=url,
                bytes=p.stat().st_size,
                sha256=sha,
            )
        )
    INTERMEDIATE.mkdir(parents=True, exist_ok=True)
    R.mkdir(parents=True, exist_ok=True)
    save(rows, "input_ledger")
    assert len(rows) == 1342, len(rows)
    return {k: v[0] for k, v in paths.items()}


def build():
    files = inputs()
    days = sorted(k[4:12] for k in files if k.startswith("NSE_"))
    assert len(days) == 617 and days == sorted(k[4:12] for k in files if k.startswith("BSE_"))
    dates = pd.to_datetime(days)
    assert (dates >= pd.Timestamp("2026-08-03")).sum() == 104
    db = pd.concat(
        [
            pd.read_json(f, convert_dates=False)
            for k, f in files.items()
            if k.startswith("actions")
        ],
        ignore_index=True,
    )
    db["date"] = pd.to_datetime(db.exDate, format="%d-%b-%Y")
    print("Ex-date records", db.groupby(db.date.dt.year).size().to_dict(), flush=True)
    act = {d: (set(g.symbol.dropna()), set(g["isin"].dropna())) for d, g in db.groupby("date")}
    cols = {
        "TckrSymb": "sym",
        "ClsPric": "c",
        "OpnPric": "o",
        "PrvsClsgPric": "prev",
        "TtlTradgVol": "q",
        "TtlTrfVal": "v",
        "TtlNbOfTxsExctd": "trades",
        "FinInstrmId": "id",
        "LwPric": "low",
        "HghPric": "high",
        "LastPric": "last",
    }
    inventory = []
    panel = []
    au = []
    for i, (s, dt) in enumerate(zip(days, dates)):
        if i % 100 == 0:
            print(i, s, flush=True)
        row = dict(date=dt)
        a = []
        for v, ext in [("NSE", "zip"), ("BSE", "csv")]:
            f = pd.read_csv(
                files[v + "_" + s + "." + ext],
                usecols=[*cols, "ISIN", "Src", "TradDt", "SctySrs"],
                low_memory=False,
            )
            assert f.Src.eq(v).all() and f.TradDt.eq(str(dt.date())).all(), (s, v)
            row[v + "_raw"] = len(f)
            f = f[f.ISIN.str.startswith("INE", na=False)]
            if v == "NSE":
                f = f[f.SctySrs.eq("EQ")]
            row[v + "_dup"] = int(f.ISIN.duplicated(keep=False).sum())
            f = f.drop_duplicates("ISIN", keep=False).set_index("ISIN")[list(cols)]
            a.append(f.rename(columns=cols).add_prefix(v[0]))
        z = a[0].join(a[1], how="inner", validate="1:1").reset_index()
        row["matched"] = len(z)
        z = z[z[["Nc", "Bc", "No", "Bo", "Nv", "Bv", "Nq", "Bq"]].gt(0).all(axis=1)].copy()
        assert z.Bid.is_unique, (s, z[z.Bid.duplicated()].head())
        row["valid"] = len(z)
        z["date"] = dt
        z["t"] = i
        syms, ids = act.get(dt, (set(), set()))
        z["ex"] = z.Nsym.isin(syms) | z.ISIN.isin(ids)
        if s >= "20260803":
            c = pd.read_csv(files["CAS_" + s + ".csv"], thousands=",", na_values=["-"]).dropna(
                how="all"
            )
            c.columns = c.columns.str.strip().str.upper()
            c = c.rename(columns={"FINAL VOLUME": "FINAL QUANTITY", "CHNG": "CHANGE"})
            c = c[
                [
                    "SYMBOL",
                    "FINAL PRICE",
                    "REFERENCE PRICE",
                    "FINAL QUANTITY",
                    "CHANGE",
                    "LOWER BAND",
                    "UPPER BAND",
                ]
            ].copy()
            c.columns = ["Nsym", "final", "ref", "aq", "change", "lower", "upper"]
            c.Nsym = c.Nsym.str.strip()
            assert c.Nsym.is_unique and c.aq.gt(0).all()
            check = c.merge(
                a[0].reset_index()[["Nsym", "Nc"]], on="Nsym", how="left", validate="1:1"
            )
            assert np.allclose(check.final, check.Nc, atol=0.00001, rtol=0)
            c["date"] = dt
            c["alt"] = (c.final - c.change).round(2)
            c["bad"] = ((c.ref - c.alt).abs() > 0.001) | (~c.ref.between(c.lower, c.upper))
            au.append(c)
            row.update(roster=len(c), bad_refs=c.bad.sum())
        panel.append(z)
        inventory.append(row)
    save(inventory, "calendar")
    cas = pd.concat(au, ignore_index=True)
    assert len(cas) == 22242 and cas.bad.sum() == 218
    assert cas.loc[cas.bad, "date"].eq("2026-11-04").all()
    assert np.allclose(
        cas.loc[cas.bad, "alt"], ((cas.lower + cas.upper) / 2)[cas.bad], rtol=0, atol=0.001
    )
    f = pd.concat(panel, ignore_index=True).merge(
        cas, on=["date", "Nsym"], how="left", validate="1:1"
    )
    f["active"] = f.aq.notna()
    f["bad"] = f.bad.eq(True)
    f["g"] = 10000 * np.log(f.Bc / f.Nc)
    f["a"] = 10000 * np.log(f.Nc / f.ref)
    f["a_correct"] = 10000 * np.log(f.Nc / f.ref.mask(f.bad, f.alt))
    f["abs_g"] = f.g.abs()
    f["opengap"] = 10000 * np.log(f.Bo / f.No)
    f["abs_open"] = f.opengap.abs()
    f["turn"] = f.Nv + f.Bv
    f["share"] = f.Bv / f.turn
    f["ret"] = 10000 * np.log(f.Nc / f.Nprev.where(f.Nprev > 0))
    f["vwap"] = f.turn / (f.Nq + f.Bq)
    f["vw_ok"] = True
    for v in "NB":
        f["vw_ok"] &= (f[v + "v"] / f[v + "q"]).between(
            f[v + "low"] - 0.05, f[v + "high"] + 0.05
        )
    f["state"] = np.select(
        [f.date < "2026-08-03", f.date < "2026-09-07", f.date < "2026-12-07"],
        ["pre", "launch", "autumn"],
        "dec",
    )
    f["cohort"] = f.Bid.isin(f.loc[(f.date == "2026-08-03") & f.active, "Bid"])
    assert f.loc[f.cohort, "Bid"].nunique() == 206
    f.to_parquet(INTERMEDIATE / "panel.parquet", index=False)
    print("Matched valid pairs", len(f), "Cohort", f.cohort.sum(), flush=True)
    print(
        f[f.cohort]
        .groupby("state")
        .agg(n=("g", "size"), days=("date", "nunique"), roster_matches=("active", "sum"))
    )


if __name__ == "__main__":
    build()
