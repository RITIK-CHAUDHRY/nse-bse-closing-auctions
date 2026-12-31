# Closing price gaps and overnight reversals after India’s auction reform

Ritik Chaudhry · Department of Chemical Engineering, Motilal Nehru National Institute of Technology Allahabad

We followed 206 shares traded on the National Stock Exchange of India (NSE) and BSE. Between 7 September and 4 December 2026, the higher price switched exchanges overnight for an average of 63.84% of shares per day. The gap narrowed for 44.70%. A change in which exchange quotes the higher price can leave the two prices further apart.

## Results in the paper

| Results | What they show |
| --- | --- |
| [Table 1](results/Table1.csv) and [Figure 1](results/Figure1.png) | Closing and opening gaps before and after the auction launch |
| [Table 2](results/Table2.csv) | Errors from using each close to predict the next session's prices |
| [Table 3](results/Table3.csv) | Whether the BSE close improves a forecast based on the NSE auction move |
| [Figure 2](results/Figure2.png) | Switching and narrowing relative to other shares on the same morning |

## Setup

We used Python 3.13.0 on Windows. From the repository root, create an environment with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. Then install the packages.

```sh
python -m pip install -r requirements.txt
```

## Run the analysis

To fetch the exchange reports and run the full study, use

```sh
python reproduce.py --download
```

If you have the archived files, you can run the study offline.

```sh
python reproduce.py --archive "path/to/archive"
```

The folder you supply must contain `raw/`, `broader/raw/` and `coverage/`. The [manifest](data/manifest.csv) gives the exact relative path, exchange URL, file size and SHA-256 digest of each input. With no arguments, `python reproduce.py` reads the default archive in `data/archive/`.

The 1,342 files total about 614 MB. They comprise 617 [NSE](https://www.nseindia.in/all-reports) and 617 [BSE](https://www.bseindia.com/markets/MarketInfo/BhavCopy.aspx) cash reports from 8 July 2024 to 31 December 2026, 104 [NSE auction reports](https://www.nseindia.in/static/reports/closing-auction-session-historical-data) starting on 3 August 2026, and four corporate action extracts. Only dates with auction reports enter the auction forecasts.

The exchanges control access and may revise or retire a file. The downloader skips existing files. Each run verifies the archive before building the panel. For corporate actions, the code also accepts reordered or reformatted JSON if the records and duplicate counts match. If a file is unavailable or fails verification, use an authorised archive copy matching the manifest.

## What the script does

[`reproduce.py`](reproduce.py) runs the analysis in order. [`panel.py`](analysis/panel.py) matches shares by ISIN each day. [`closing_gaps.py`](analysis/closing_gaps.py) measures each signed gap as `10,000 × ln(BSE close / NSE close)` in basis points. We take the median absolute gap across shares each day, then average the daily medians.

The main comparison pairs 6 May–31 July with 7 September–4 December 2026. Both periods have 61 trading sessions. The first 25 sessions after launch and the 18 sessions under the December rules enter separate comparisons. We chose the windows after inspecting the initial 2026 data and before extending the history to 2024. These comparisons cannot isolate the effect of the August reform.

We resample dates in blocks of five sessions, roughly one trading week, to keep common shocks and short runs of related days together. The main estimate also uses one- and ten-session blocks as sensitivity checks. [Matching](analysis/matching.py) and [weighting](analysis/overlap.py) compare the launch group with shares outside the auction.

For the [overnight analysis](analysis/overnight.py), we require consecutive sessions with stable identifiers and trading rules. We exclude next-day ex-dates and inconsistent previous closes. We added the [peer comparison](analysis/peer_comparison.py) after seeing the initial results. It pairs each closing gap with other shares' opening gaps on the same morning. The nine groups combine thirds of January–April return volatility and BSE turnover share.

The [forecast models](analysis/forecasts.py) use only information known at each weekly refit. The main run excludes the inconsistent auction references on 4 November 2026. Separate runs use the reported references and the values reconstructed from final prices and reported changes. The [price audit](analysis/audit.py) checks the calculations against exchange records, and [the NSE benchmark](analysis/nse_benchmark.py) repeats the 25 daily regressions used in the paper.

## Outputs and verification

All generated files stay in `outputs/`. The five files in `results/` serve only as references.

| Location | Contents |
| --- | --- |
| `outputs/intermediate/` | Matched panels, input ledger, membership and weighting files |
| `outputs/analysis/` | 54 CSVs covering estimates, robustness checks and validation |
| `outputs/tables/` and `outputs/figures/` | The three paper tables and two PNG figures |
| `outputs/validation_report.txt` | Test results from the latest verification |

A full run automatically checks all 54 CSV files against the combined SHA-256 digest recorded before release. The [test](tests/test_replication.py) hashes each file, sorts the checksums by filename and hashes the resulting list. It also compares the five paper files byte for byte with `results/`. Differences in numerical libraries, fonts or PNG encoders across systems can cause an exact check to fail. The report identifies the failed check.

After the first full run, `python reproduce.py --paper-only` rebuilds the tables and figures from the generated CSVs. Use `--figures-only` to redraw the figures or `--compare-only` to repeat verification. To run the tests separately, use `python -m unittest discover -s tests -v`. Before a full run, only the manifest and reference-file checks can run.
