"""Download missing reports from the exchanges and verify each one before saving it."""

import hashlib
import json
import time
from urllib.parse import urlsplit

import pandas as pd
import requests

from .panel import inputs
from .paths import MANIFEST, ROOT


def run():
    allowed = {
        "www.bseindia.com",
        "nsearchives.nseindia.com",
        "nsearchives.nseindia.in",
        "www.nseindia.in",
    }
    folders = {
        (ROOT / "broader" / "raw").resolve(),
        (ROOT / "raw").resolve(),
        (ROOT / "coverage").resolve(),
    }
    s = requests.Session()
    s.headers.update(
        {"User-Agent": "ClosingAuctionReplication/1.0 (research)", "Accept": "*/*"}
    )
    errors = []
    for a in pd.read_csv(MANIFEST).itertuples():
        p = (ROOT / a.path).resolve()
        u = urlsplit(a.url)
        if (
            p.parent not in folders
            or p.name != a.file
            or u.scheme != "https"
            or u.hostname not in allowed
        ):
            raise ValueError(a.path)
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        for j in range(3):
            try:
                res = s.get(a.url, timeout=45, allow_redirects=False)
                if res.status_code != 200:
                    raise ValueError("HTTP " + str(res.status_code))
                raw = res.content
                if hashlib.sha256(raw).hexdigest() != a.sha256:
                    if not p.name.endswith(".json"):
                        raise ValueError("Archive differs from original")
                    records = sorted(json.dumps(x, sort_keys=True) for x in json.loads(raw))
                    if (
                        hashlib.sha256(json.dumps(records).encode()).hexdigest()
                        != a.canonical_sha256
                    ):
                        raise ValueError("Action records changed")
                with p.open("xb") as fp:
                    fp.write(raw)
                print(p.name, flush=True)
                time.sleep(0.4)
                break
            except Exception as e:
                if j == 2:
                    errors.append((p.name, str(e)))
                else:
                    time.sleep(3 * (j + 1))
    if errors:
        raise RuntimeError(errors)
    print("Verified", len(inputs()), "sources")


if __name__ == "__main__":
    run()
