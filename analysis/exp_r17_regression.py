"""R17 - Regression of the continuous KPIs (throughput fraction, loss rate), the formulation used by most
earlier WLAN throughput studies, and the class accuracy obtained by thresholding the prediction.
Tuned like R11 (GroupKFold by seed, seeds 1-4, MAE). Output: results/r17_regression.json"""
from itertools import product
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from common import load_dataset, features_for, runwise_split, SEED, save_json

G = {"SVM": {"C": [1, 10], "gamma": [0.05, 0.1, 0.5], "epsilon": [0.01]},
     "DT": {"max_depth": [6, 8, 10, 12, 16], "min_samples_leaf": [1, 5, 10, 20]},
     "RF": {"n_estimators": [100], "max_features": [0.3, 0.5, 1.0], "min_samples_leaf": [1, 3]},
     "ANN": {"hidden_layer_sizes": [(64,), (128,), (128, 64), (64, 64, 32)], "alpha": [1e-5, 1e-3, 1e-2]},
     "KNN": {"n_neighbors": [3, 5, 7, 11, 21, 31], "weights": ["uniform", "distance"]},
     "HGB": {"learning_rate": [0.03, 0.1, 0.3], "max_leaf_nodes": [8, 16, 31], "max_iter": [300]}, "Linear": {}}
B = {"SVM": SVR, "DT": DecisionTreeRegressor, "RF": RandomForestRegressor, "ANN": MLPRegressor, "KNN": KNeighborsRegressor,
     "HGB": HistGradientBoostingRegressor, "Linear": LinearRegression}


def make(m, p):
    k = {"random_state": SEED} if m in ("DT", "RF", "ANN", "HGB") else {}
    if m == "ANN": k.update(max_iter=1000, tol=1e-7, n_iter_no_change=20)   # KPI errors are small, so the default tol stops too early
    if m == "HGB": k["early_stopping"] = False
    e = B[m](**k, **p)
    return e if m in ("DT", "RF", "HGB") else make_pipeline(StandardScaler(), e)


def cvs(m, p, Xa, ya, Xb, yb):
    return mean_absolute_error(yb, make(m, p).fit(Xa, ya).predict(Xb))


df = load_dataset(); tr, te = runwise_split(df); out = {}
for task, tgt, y, cuts, right in [("throughput", "thr_frac", "y_thr", [.30, .70], False), ("packet_loss", "loss_rate", "y_loss", [.01, .05], True)]:
    X = features_for(task); A, a, C, c = tr[X].to_numpy(), tr[tgt].to_numpy(), te[X].to_numpy(), te[tgt].to_numpy(); out[task] = {}
    folds = list(GroupKFold(4).split(A, groups=tr.seed)); jobs = [(m, dict(zip(G[m], v))) for m in G for v in product(*G[m].values())]
    s = np.array(Parallel(n_jobs=-1)(delayed(cvs)(m, p, A[i], a[i], A[j], a[j]) for m, p in jobs for i, j in folds)).reshape(len(jobs), 4).mean(1)
    for m in G:
        p = min(((v, q) for v, (n, q) in zip(s, jobs) if n == m), key=lambda t: t[0])[1]
        h = np.clip(make(m, p).fit(A, a).predict(C), 0, 1)
        out[task][m] = {"params": str(p), "mae": mean_absolute_error(c, h), "rmse": root_mean_squared_error(c, h), "r2": r2_score(c, h), "class_accuracy": 100 * (np.digitize(h, cuts, right=right) == te[y]).mean()}
        print(task, m, out[task][m], flush=True)
save_json(out, "r17_regression.json")
