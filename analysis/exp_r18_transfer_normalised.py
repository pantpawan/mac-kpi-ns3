"""R18 - Leave-one-standard-out transfer with inputs made comparable between standards.
raw: features as in the paper. rate: retransmission and collision counts per station converted to BSS totals
and divided by the PHY rate. zscore: each feature standardised within its own standard; this uses the
unlabelled inputs of the withheld standard, so it is unsupervised adaptation, not zero-shot transfer.
Output: results/r18_transfer_normalised.json"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
import common
from common import load_dataset, make_model, features_for, EXTENDED, TASKS, save_json
common.N_JOBS = 1


def fit(m, task, a, ya, b, yb):
    p = make_model(m, task).fit(a, ya).predict(b); return 100 * accuracy_score(yb, p), f1_score(yb, p, average="macro", zero_division=0)


df = load_dataset(); out = {}
for task, y in TASKS.items():
    F = [f for f in features_for(task) if f != "beacon_ms"]; V = {"raw": df[F].astype(float)}
    r = V["raw"].copy()
    for c in ("retx_per_sta", "coll_per_sta"):
        if c in r: r[c] = r[c] * df.n_sta / df.phy_rate_mbps
    V["rate"] = r; g = V["raw"].groupby(df.standard); V["zscore"] = (V["raw"] - g.transform("mean")) / g.transform("std")
    keys = [(m, v, s) for m in EXTENDED for v in V for s in ("n", "ac", "ax")]
    R = Parallel(n_jobs=-1)(delayed(fit)(m, task, V[v][df.standard != s].to_numpy(), df[y][df.standard != s].to_numpy(), V[v][df.standard == s].to_numpy(), df[y][df.standard == s].to_numpy()) for m, v, s in keys)
    out[task] = {"majority": {s: 100 * df[df.standard == s][y].value_counts(normalize=True).max() for s in ("n", "ac", "ax")}}
    for (m, v, s), (acc, f1) in zip(keys, R): out[task].setdefault(m, {}).setdefault(v, {})[s] = {"accuracy": acc, "macro_f1": f1}
    for v in V:
        q = np.array([[out[task][m][v][s]["accuracy"] for s in ("n", "ac", "ax")] for m in EXTENDED]); mj = np.array(list(out[task]["majority"].values()))
        out[task][f"summary_{v}"] = {"mean_accuracy": q.mean(), "min": q.min(), "max": q.max(), "below_majority": int((q < mj).sum()), "cases": q.size,
                                     "mean_macro_f1": np.mean([out[task][m][v][s]["macro_f1"] for m in EXTENDED for s in ("n", "ac", "ax")])}
        print(task, v, out[task][f"summary_{v}"], q.round(1).tolist(), flush=True)
save_json(out, "r18_transfer_normalised.json")
