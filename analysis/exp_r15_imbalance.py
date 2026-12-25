"""R15 - Class-imbalance mitigation on the two imbalanced tasks: random oversampling of the training
partition to equal class counts (all models) against no mitigation. The test partition is untouched.
Differences have run-level bootstrap 95% intervals. Output: results/r15_imbalance.json"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score, recall_score
import common
from common import load_dataset, make_model, features_for, runwise_split, run_bootstrap, EXTENDED, TASKS, SEED, save_json
common.N_JOBS = 1


def fit(m, task, X, y, Xb):
    return make_model(m, task).fit(X, y).predict(Xb)


def f1m(y, p):
    c = np.bincount(3 * y + p, minlength=9).reshape(3, 3); s = c.sum(0) + c.sum(1)
    return np.mean(2 * np.diag(c) / np.maximum(s, 1))


df = load_dataset(); tr, te = runwise_split(df); out = {}; rng = np.random.default_rng(SEED)
for task, minority in [("throughput", 2), ("packet_loss", 1)]:
    y = TASKS[task]; X = features_for(task); A, ya, B, yb = tr[X].to_numpy(), tr[y].to_numpy(), te[X].to_numpy(), te[y].to_numpy()
    n = np.bincount(ya).max(); I = np.concatenate([np.r_[np.where(ya == c)[0], rng.choice(np.where(ya == c)[0], n - (ya == c).sum())] for c in np.unique(ya)])
    P = Parallel(n_jobs=-1)(delayed(fit)(m, task, A[i], ya[i], B) for m in EXTENDED for i in (np.arange(len(ya)), I)); out[task] = {}
    for j, m in enumerate(EXTENDED):
        p0, p1 = P[2 * j], P[2 * j + 1]
        s = lambda p: {"accuracy": 100 * accuracy_score(yb, p), "macro_f1": f1_score(yb, p, average="macro"),
                       "minority_recall": recall_score(yb, p, average=None)[minority], "minority_f1": f1_score(yb, p, average=None)[minority]}
        out[task][m] = {"none": s(p0), "oversampled": s(p1),
                        "delta_macro_f1": run_bootstrap(te.run.to_numpy(), lambda i: f1m(yb[i], p1[i]) - f1m(yb[i], p0[i]))}
        print(task, m, out[task][m], flush=True)
save_json(out, "r15_imbalance.json")
