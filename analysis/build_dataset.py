"""Merge per-run CSVs, apply labels and the RSSI outlier rule, write data/dataset.csv.
Usage: python analysis/build_dataset.py [data/raw]"""
import glob, os, sys
import pandas as pd
from common import DATA, RSSI_THRESHOLD_DBM, label, save_json

raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "raw")
files = sorted(glob.glob(os.path.join(raw, "*.csv")))
if not files:
    sys.exit(f"no CSV files in {raw}; run scripts/run_sweep.sh first")
df = pd.concat((pd.read_csv(f) for f in files), ignore_index=True)
df = label(df)
before = len(df)
no_rx = int(df.rssi_dbm.isna().sum())          # windows in which the AP decoded no data frame at all
df = df[df.rssi_dbm.notna()]
removed = df[df.rssi_dbm < RSSI_THRESHOLD_DBM]
df = df[df.rssi_dbm >= RSSI_THRESHOLD_DBM].reset_index(drop=True)
os.makedirs(DATA, exist_ok=True)
df.to_csv(os.path.join(DATA, "dataset.csv"), index=False)
acc = {"runs": len(files), "observations_before": before, "no_reception_windows": no_rx, "removed": len(removed), "observations_after": len(df),
       "removed_by_standard": removed.standard.value_counts().to_dict(),
       "class_distribution": {t: df[c].value_counts(normalize=True).sort_index().round(4).to_dict()
                              for t, c in [("throughput", "y_thr"), ("collision", "y_coll"), ("packet_loss", "y_loss")]},
       "class_distribution_by_standard": {t: {s: g[c].value_counts(normalize=True).sort_index().round(4).to_dict()
                                              for s, g in df.groupby("standard")}
                                          for t, c in [("throughput", "y_thr"), ("collision", "y_coll"), ("packet_loss", "y_loss")]},
       "observations_by_standard": df.standard.value_counts().to_dict(),
       "sta_heard_fraction": float((df.n_sta_heard / df.n_sta).mean()),
       "feature_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in
                          ["rssi_dbm", "snr_db", "retx_per_sta", "coll_per_sta", "cu_pct", "cw_mean"]}}
save_json(acc, "dataset_accounting.json")
print(acc)
