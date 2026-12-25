"""R11 - Uniform hyperparameter search for all five models on all three tasks. RUN THIS FIRST.
Every model is tuned with the same 4-fold GroupKFold by seed inside seeds 1-4, selecting on accuracy;
the seed-5 test partition is never used for selection. The selected values are written to
results/tuned_params.json, which every other script reads.
Outputs: results/tuned_params.json, results/r11_uniform_tuning.json, paper_figures/figR11_uniform_tuning.png"""
from itertools import product
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold
import common
from common import load_dataset, make_model, features_for, runwise_split, MODELS, TASKS, save_json
from plots import plot_r11

GRIDS = {
    "SVM": {"C": [0.1, 1, 10, 100, 1000], "gamma": [0.005, 0.01, 0.05, 0.1, 0.5]},
    "DT": {"max_depth": [3, 4, 6, 8, 10, 12, 16], "min_samples_leaf": [1, 5, 10, 20, 40]},
    "RF": {"n_estimators": [100, 250, 500], "max_features": [1, "sqrt", 0.5, 0.8]},
    "ANN": {"hidden": [(32,), (64,), (128,), (64, 32), (128, 64), (64, 64, 32)], "alpha": [1e-5, 3e-4, 1e-3, 1e-2]},
    "KNN": {"k": [3, 5, 7, 11, 15, 21, 31, 41], "weights": ["uniform", "distance"]},
}
MANUSCRIPT = {"SVM": {"C": 10, "gamma": 0.05}, "DT": {"max_depth": 6, "min_samples_leaf": 5},
              "RF": {"n_estimators": 250, "max_features": "sqrt"}, "ANN": {"hidden": (64,), "alpha": 3e-4},
              "KNN": {"k": 11, "weights": "uniform"}}
common.N_JOBS = 1   # parallelism is over (candidate, fold), not inside the forest


def score(m, task, p, Xa, ya, Xb, yb):
    return accuracy_score(yb, make_model(m, task, p).fit(Xa, ya).predict(Xb))


if __name__ == "__main__":
    df = load_dataset(); tr, te = runwise_split(df)
    out, tuned = {}, {}
    for task, y in TASKS.items():
        X = features_for(task); out[task], tuned[task] = {}, {}
        folds = list(GroupKFold(n_splits=4).split(tr, groups=tr["seed"]))
        Xt, yt = tr[X].to_numpy(), tr[y].to_numpy()
        for m in MODELS:
            cands = [dict(zip(GRIDS[m], v)) for v in product(*GRIDS[m].values())]
            sc = Parallel(n_jobs=-1)(delayed(score)(m, task, p, Xt[a], yt[a], Xt[b], yt[b]) for p in cands for a, b in folds)
            cv = np.array(sc).reshape(len(cands), len(folds)).mean(1)
            best = cands[int(cv.argmax())]; tuned[task][m] = best
            test = {k: 100 * accuracy_score(te[y], make_model(m, task, p).fit(Xt, yt).predict(te[X].to_numpy()))
                    for k, p in [("paper", MANUSCRIPT[m]), ("uniform", best)]}
            out[task][m] = {**test, "cv_uniform": 100 * float(cv.max()),
                            "cv_paper": 100 * float(cv[cands.index(MANUSCRIPT[m])]), "best_params": {k: str(v) for k, v in best.items()},
                            "at_grid_edge": {k: best[k] in (v[0], v[-1]) for k, v in GRIDS[m].items()}, "n_candidates": len(cands)}
            print(task, m, out[task][m], flush=True)
    save_json(tuned, "tuned_params.json"); save_json(out, "r11_uniform_tuning.json")
    plot_r11(out["throughput"])
