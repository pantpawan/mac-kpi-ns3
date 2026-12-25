"""Extended-range examples: how the -88 dBm mean-RSSI rule behaves when stations can lie out of range.
These runs illustrate the rule. They are not part of the benchmark dataset, they are not used to train
or test any model, and they do not try to match the 840 removals of the paper's original dataset.
Usage: python exp_extended_range.py [../data/raw_extended]   Outputs: results/extended_range.json, .csv"""
import glob, os, re, sys
import numpy as np, pandas as pd
from common import RESULTS, ROOT, RSSI_THRESHOLD_DBM, label, save_json

raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "raw_extended")
parts = []
for f in sorted(glob.glob(os.path.join(raw, "*.csv"))):
    d = pd.read_csv(f); d["area_m"] = int(re.search(r"_A(\d+)_", f).group(1)); d["file"] = os.path.basename(f)[:-4]; parts.append(d)
df = label(pd.concat(parts, ignore_index=True))
df["removed"] = df.rssi_link_dbm < RSSI_THRESHOLD_DBM           # mean over all N stations
df["no_decoded_frame"] = df.rssi_dbm.isna()
df["below_frac"] = df.n_sta_below_sens / df.n_sta
df["heard_frac"] = df.n_sta_heard / df.n_sta


def summary(g):
    return {"windows": len(g), "runs": int(g.file.nunique()), "removed": int(g.removed.sum()), "removed_pct": 100 * g.removed.mean(),
            "link_rssi_min": g.rssi_link_dbm.min(), "link_rssi_max": g.rssi_link_dbm.max(),
            "stations_below_pct": 100 * g.below_frac.mean(), "stations_heard_pct": 100 * g.heard_frac.mean(),
            "no_decoded_frame": int(g.no_decoded_frame.sum()),
            "decoded_rssi_min": g.rssi_dbm.min(), "removed_by_decoded_rssi": int((g.rssi_dbm < RSSI_THRESHOLD_DBM).sum()),
            "thr_low_pct": 100 * (g.y_thr == 0).mean(), "loss_severe_pct": 100 * (g.y_loss == 2).mean()}


out = {"all": summary(df), "by_area": {str(a): summary(g) for a, g in df.groupby("area_m")},
       "by_area_standard": {f"{a}_{s}": summary(g) for (a, s), g in df.groupby(["area_m", "standard"])},
       "retained": summary(df[~df.removed]), "removed": summary(df[df.removed])}
# example runs: per area, the run whose mean RSSI is closest to the area's median (N = 10, L = 50%), one per standard in turn
ex = []
for a, s in zip([100, 150, 200], ["n", "ac", "ax"]):
    g = df[(df.area_m == a) & (df.standard == s) & (df.n_sta == 10) & (df.load == 0.5)].groupby("file").agg(
        rssi_link=("rssi_link_dbm", "first"), below=("n_sta_below_sens", "first"), heard=("n_sta_heard", "mean"),
        thr=("thr_frac", "mean"), loss=("loss_rate", "mean"), decoded=("rssi_dbm", "mean"))
    ex.append({"file": (f := (g.rssi_link - g.rssi_link.median()).abs().idxmin()), **g.loc[f].to_dict()})
out["examples"] = ex
save_json(out, "extended_range.json")
df.to_csv(os.path.join(RESULTS, "extended_range_windows.csv"), index=False)
pd.set_option("display.width", 220)
print(pd.DataFrame({k: v for k, v in {**out["by_area"], **out["by_area_standard"], "all": out["all"], "retained": out["retained"], "removed": out["removed"]}.items()}).T.round(1).to_string()); print(pd.DataFrame(ex))
