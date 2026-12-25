"""R14 - How much does a random sample-level split inflate accuracy? The same models are scored with
(a) the seed rotation (five folds, whole runs held out) and (b) five shuffled folds of single windows
(windows of one run on both sides). Both use 80/20 partitions and identical hyperparameters.
A fully grown forest and 1-NN are added because they can memorise runs.
Output: results/r14_split_leakage.json"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
import common
from common import load_dataset, make_model, features_for, EXTENDED, TASKS, SEED, save_json
common.N_JOBS = 1
VARIANTS = EXTENDED + ["1-NN"]


def one(m, task, Xa, ya, Xb, yb):
    mdl = make_model("KNN", task, {"k": 1}) if m == "1-NN" else make_model(m, task)
    p = mdl.fit(Xa, ya).predict(Xb); return 100 * accuracy_score(yb, p), f1_score(yb, p, average="macro")


df = load_dataset(); out = {}
for task, y in TASKS.items():
    X, Y, g = df[features_for(task)].to_numpy(), df[y].to_numpy(), df.seed.to_numpy(); out[task] = {}
    runwise = [(np.where(g != s)[0], np.where(g == s)[0]) for s in range(1, 6)]
    rand = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, Y))
    res = Parallel(n_jobs=-1)(delayed(one)(m, task, X[a], Y[a], X[b], Y[b]) for m in VARIANTS for f in (runwise, rand) for a, b in f)
    r = np.array(res).reshape(len(VARIANTS), 2, 5, 2)
    for i, m in enumerate(VARIANTS):
        out[task][m] = {"runwise": r[i, 0, :, 0].mean(), "runwise_sd": r[i, 0, :, 0].std(ddof=1), "random": r[i, 1, :, 0].mean(), "random_sd": r[i, 1, :, 0].std(ddof=1),
                        "inflation": r[i, 1, :, 0].mean() - r[i, 0, :, 0].mean(), "inflation_f1": r[i, 1, :, 1].mean() - r[i, 0, :, 1].mean()}
        print(task, m, {k: round(v, 3) for k, v in out[task][m].items()}, flush=True)
save_json(out, "r14_split_leakage.json")
