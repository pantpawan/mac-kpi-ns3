"""Main benchmark on the run-wise split (seeds 1-4 train, seed 5 test): Clopper-Pearson intervals,
McNemar tests with Bonferroni correction (throughput), per-standard accuracy, error location and training time.
Also rotates the test seed over 1-5 to show the variance that one test seed hides (hyperparameters stay
those selected on seeds 1-4, so rotations 1-4 are slightly optimistic).
Outputs: results/main_benchmark.json, results/predictions_seed5.csv"""
import itertools, os, time
import numpy as np
import common
from scipy.stats import beta, binomtest
from sklearn.metrics import accuracy_score, f1_score
from common import load_dataset, make_model, features_for, runwise_split, TASKS, MODELS, BASELINES, RESULTS, save_json

common.N_JOBS = 1


def cp(k, n, a=0.05):
    return [100 * (beta.ppf(a / 2, k, n - k + 1) if k else 0), 100 * (beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1)]


df = load_dataset(); tr, te = runwise_split(df); out = {"n_train": len(tr), "n_test": len(te)}
pred = te[["standard", "n_sta", "load", "seed", "run", "window", "thr_frac", "loss_rate", "coll_per_sta"] + list(TASKS.values())].copy()
for task, y in TASKS.items():
    X = features_for(task); out[task] = {}
    for m in MODELS + BASELINES:
        t = time.perf_counter(); mdl = make_model(m, task).fit(tr[X], tr[y]); fit = time.perf_counter() - t
        p = mdl.predict(te[X]); pred[f"{task}_{m}"] = p; ok = p == te[y].to_numpy()
        out[task][m] = {"accuracy": 100 * ok.mean(), "ci": cp(int(ok.sum()), len(ok)), "fit_s": fit,
                        "by_standard": {s: 100 * float(ok[(te.standard == s).to_numpy()].mean()) for s in ["n", "ac", "ax"]}}
        rot_a, rot_f = [], []
        for s in range(1, 6):
            a, b = df[df.seed != s], df[df.seed == s]; q = make_model(m, task).fit(a[X], a[y]).predict(b[X])
            rot_a.append(100 * accuracy_score(b[y], q)); rot_f.append(f1_score(b[y], q, average="macro", zero_division=0))
        out[task][m].update(rotation_accuracy=rot_a, rotation_mean=np.mean(rot_a), rotation_sd=np.std(rot_a, ddof=1),
                            rotation_macro_f1_mean=np.mean(rot_f), rotation_macro_f1_sd=np.std(rot_f, ddof=1))
        print(task, m, {k: v for k, v in out[task][m].items() if k != "by_standard"}, flush=True)
    C = {m: pred[f"{task}_{m}"].to_numpy() == te[y].to_numpy() for m in MODELS}
    out[task]["mcnemar"] = []
    for a, b in itertools.combinations(MODELS, 2):
        n10, n01 = int((C[a] & ~C[b]).sum()), int((~C[a] & C[b]).sum())
        out[task]["mcnemar"].append({"pair": f"{a}-{b}", "diff": 100 * (C[a].mean() - C[b].mean()), "n10": n10, "n01": n01,
                                     "p": binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0})
# where the throughput errors sit
e = {}
for m in MODELS:
    wrong = pred[f"throughput_{m}"] != pred.y_thr
    near = np.minimum((pred.thr_frac - 0.3).abs(), (pred.thr_frac - 0.7).abs()) <= 0.02
    e[m] = {"errors": int(wrong.sum()), "adjacent": int((wrong & ((pred[f"throughput_{m}"] - pred.y_thr).abs() == 1)).sum()),
            "within_0.02_of_threshold": int((wrong & near).sum())}
e["share_of_test_within_0.02"] = float(near.mean())
out["throughput_error_location"] = e
save_json(out, "main_benchmark.json"); pred.to_csv(os.path.join(RESULTS, "predictions_seed5.csv"), index=False)
