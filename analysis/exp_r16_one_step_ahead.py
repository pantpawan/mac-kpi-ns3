"""R16 - One-step-ahead classification: inputs from window t, label from window t+1 of the same run.
Persistence (the class of window t) is the reference. Inputs: the paper's features, or these plus the
three KPI values of window t. Differences to persistence have run-level bootstrap intervals.
Output: results/r16_one_step_ahead.json"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, f1_score
import common
from common import load_dataset, make_model, features_for, run_bootstrap, EXTENDED, TASKS, save_json
common.N_JOBS = 1
KPI = ["thr_frac", "loss_rate", "coll_per_sta"]


def fit(m, task, a, ya, b):
    return make_model(m, task).fit(a, ya).predict(b)


df = load_dataset().sort_values(["run", "window"]).reset_index(drop=True); out = {}
for task, y in TASKS.items():
    d = df.copy(); d["next"] = d.groupby("run")[y].shift(-1); d = d[d.next.notna()]; d["next"] = d.next.astype(int)
    tr, te = d[d.seed <= 4], d[d.seed == 5]; yb = te.next.to_numpy(); pers = te[y].to_numpy(); chg = pers != yb
    F = features_for(task); FK = F + [k for k in KPI if k not in F]
    P = Parallel(n_jobs=-1)(delayed(fit)(m, task, tr[f].to_numpy(), tr.next.to_numpy(), te[f].to_numpy()) for m in EXTENDED for f in (F, FK))
    out[task] = {"n_test": len(te), "change_share": 100 * chg.mean(), "n_change": int(chg.sum()), "persistence": {"accuracy": 100 * (~chg).mean(), "macro_f1": f1_score(yb, pers, average="macro")}}
    for j, m in enumerate(EXTENDED):
        out[task][m] = {}
        for name, p in (("features", P[2 * j]), ("features+kpi", P[2 * j + 1])):
            out[task][m][name] = {"accuracy": 100 * accuracy_score(yb, p), "macro_f1": f1_score(yb, p, average="macro"), "accuracy_on_changes": 100 * (p == yb)[chg].mean(),
                                  "vs_persistence": run_bootstrap(te.run.to_numpy(), lambda i: 100 * ((p == yb)[i].mean() - (~chg)[i].mean()))}
        print(task, m, {k: (round(v["accuracy"], 2), round(v["accuracy_on_changes"], 1), v["vs_persistence"]["lo"], v["vs_persistence"]["hi"]) for k, v in out[task][m].items()}, flush=True)
    print(task, out[task]["persistence"], out[task]["change_share"])
save_json(out, "r16_one_step_ahead.json")
