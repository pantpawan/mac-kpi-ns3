"""R13 - Gradient-boosted trees as a further model family, tuned with the protocol of R11
(4-fold GroupKFold by seed on seeds 1-4, accuracy, no class weights) and compared with the other models by
a run-level bootstrap (Holm-adjusted over the six comparisons per task). RUN BEFORE R14-R18.
Outputs: results/tuned_hgb.json, results/r13_boosting.json"""
import os, pickle, time
from itertools import product
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold
import common
from common import load_dataset, make_model, features_for, runwise_split, run_bootstrap, EXTENDED, TASKS, save_json

GRID = {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [4, 8, 16, 31], "min_samples_leaf": [20, 50], "max_iter": [100, 300]}
common.N_JOBS = 1


def score(p, task, Xa, ya, Xb, yb):
    return accuracy_score(yb, make_model("HGB", task, p).fit(Xa, ya).predict(Xb))


def holm(p):
    o, run, out = np.argsort(p), 0, np.zeros(len(p))
    for r, i in enumerate(o):
        run = max(run, min(1, (len(p) - r) * p[i])); out[i] = run
    return out.tolist()


if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    df = load_dataset(); tr, te = runwise_split(df); tuned, out = {}, {}
    cands = [dict(zip(GRID, v)) for v in product(*GRID.values())]
    for task, y in TASKS.items():
        X = features_for(task); Xt, yt = tr[X].to_numpy(), tr[y].to_numpy()
        folds = list(GroupKFold(n_splits=4).split(tr, groups=tr["seed"]))
        sc = Parallel(n_jobs=-1)(delayed(score)(p, task, Xt[a], yt[a], Xt[b], yt[b]) for p in cands for a, b in folds)
        cv = np.array(sc).reshape(len(cands), -1).mean(1); tuned[task] = cands[int(cv.argmax())]
        out[task] = {"cv": 100 * float(cv.max()), "params": tuned[task]}
    save_json(tuned, "tuned_hgb.json")
    for task, y in TASKS.items():
        X = features_for(task); yv = te[y].to_numpy(); P = {}
        for m in EXTENDED:
            P[m] = make_model(m, task).fit(tr[X], tr[y]).predict(te[X])
        p = P["HGB"]
        rot = [100 * accuracy_score(df[df.seed == s][y], make_model("HGB", task).fit(df[df.seed != s][X], df[df.seed != s][y]).predict(df[df.seed == s][X])) for s in range(1, 6)]
        out[task].update(accuracy=100 * accuracy_score(yv, p), macro_f1=f1_score(yv, p, average="macro"), kappa=cohen_kappa_score(yv, p),
                         rotation_mean=np.mean(rot), rotation_sd=np.std(rot, ddof=1))
        others = [m for m in EXTENDED if m != "HGB"]; ok = {m: (P[m] == yv) for m in EXTENDED}
        b = run_bootstrap(te.run.to_numpy(), lambda i: np.array([100 * (ok["HGB"][i].mean() - ok[m][i].mean()) for m in others]))
        out[task]["vs"] = {m: {k: b[k][j] for k in b} | {"p_holm": h} for j, (m, h) in enumerate(zip(others, holm(b["p"])))}
        print(task, out[task], flush=True)
    # cost of the throughput models on one core, all measured in the same session
    from threadpoolctl import threadpool_limits
    X = features_for("throughput"); cost = {}; A = te[X].to_numpy()
    with threadpool_limits(1):
        for m in EXTENDED:
            mdl = make_model(m).fit(tr[X].to_numpy(), tr.y_thr); n = 500 if m == "RF" else 2000
            for i in range(100): mdl.predict(A[i:i + 1])
            t = []
            for i in range(n):
                s = time.perf_counter(); mdl.predict(A[i:i + 1]); t.append(1e3 * (time.perf_counter() - s))
            r = []
            for _ in range(5):
                s = time.perf_counter(); mdl.predict(A); r.append(1e3 * (time.perf_counter() - s) / len(A))
            cost[m] = {"single_median_ms": np.median(t), "batch_ms": np.median(r), "size_kB": len(pickle.dumps(mdl)) / 1024}
    out["cost"] = cost; print(cost)
    save_json(out, "r13_boosting.json")
