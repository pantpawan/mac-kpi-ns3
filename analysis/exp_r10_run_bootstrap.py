"""R10 - Run-level (cluster) bootstrap on the seed-5 test partition, throughput task.
Resamples the 300 test runs with replacement (all observations of a run kept together),
B = 2000 replicates, seed 2026, percentile 95% intervals. Paired model differences are computed
on the same resampled runs; two-sided bootstrap p-values are Holm-adjusted over the 10 pairs.
Outputs: results/r10_run_bootstrap.json, paper_figures/figR10_run_bootstrap.png"""
import itertools
import numpy as np
from sklearn.metrics import f1_score
from common import load_dataset, make_model, features_for, runwise_split, MODELS, save_json, SEED
from plots import plot_r10

B = 2000
df = load_dataset(); tr, te = runwise_split(df); task, y = "throughput", "y_thr"; X = features_for(task)
te = te.reset_index(drop=True)
correct = {m: (make_model(m, task).fit(tr[X], tr[y]).predict(te[X]) == te[y].values) for m in MODELS}
preds = {}
runs = te["run"].values; uniq = np.unique(runs); idx = {r: np.where(runs == r)[0] for r in uniq}
rng = np.random.default_rng(SEED)
boot = {m: [] for m in MODELS}
draws = [np.concatenate([idx[r] for r in rng.choice(uniq, size=len(uniq), replace=True)]) for _ in range(B)]
for m in MODELS:
    c = correct[m]
    boot[m] = np.array([c[d].mean() for d in draws]) * 100
out = {"B": B, "seed": SEED, "n_runs": int(len(uniq)), "interval": "percentile 95%",
       "accuracy": {m: {"point": float(correct[m].mean() * 100), "lo": float(np.percentile(boot[m], 2.5)),
                        "hi": float(np.percentile(boot[m], 97.5))} for m in MODELS}, "pairs": []}
pairs = []
for a, b in itertools.combinations(MODELS, 2):
    d = boot[a] - boot[b]; point = (correct[a].mean() - correct[b].mean()) * 100
    p = min(1.0, 2 * (min((d <= 0).sum(), (d >= 0).sum()) + 1) / (B + 1))   # never exactly zero
    pairs.append({"pair": f"{a}-{b}", "diff": float(point), "lo": float(np.percentile(d, 2.5)),
                  "hi": float(np.percentile(d, 97.5)), "p": float(p)})
order = np.argsort([q["p"] for q in pairs]); k = len(pairs); running = 0
for rank, i in enumerate(order):  # Holm step-down
    running = max(running, min(1.0, (k - rank) * pairs[i]["p"])); pairs[i]["p_holm"] = running
out["pairs"] = pairs
save_json(out, "r10_run_bootstrap.json")
for q in pairs:
    print(q)
plot_r10(pairs)
