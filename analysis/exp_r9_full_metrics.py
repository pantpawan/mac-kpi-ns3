"""R9 - Full metrics for every model and task on the run-wise split (seed 5 test), plus logistic-regression and majority baselines.
Outputs: results/r9_full_metrics.json (accuracy, balanced accuracy, macro/weighted F1, kappa, MCC,
per-class P/R/F1, confusion matrices, supports), paper_figures/figR9_macro_f1.png"""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score,
                             matthews_corrcoef, precision_recall_fscore_support, confusion_matrix)
from common import load_dataset, make_model, features_for, runwise_split, TASKS, MODELS, BASELINES, save_json
from plots import plot_r9

df = load_dataset(); tr, te = runwise_split(df)
out, fig = {}, {m: {} for m in MODELS + BASELINES}
for task, y in TASKS.items():
    X = features_for(task); out[task] = {"support": te[y].value_counts().sort_index().to_dict()}
    for m in MODELS + BASELINES:
        mdl = make_model(m, task)
        p = mdl.fit(tr[X], tr[y]).predict(te[X])
        P, R, F, S = precision_recall_fscore_support(te[y], p, zero_division=0)
        out[task][m] = {"accuracy": accuracy_score(te[y], p), "balanced_accuracy": balanced_accuracy_score(te[y], p),
                        "macro_f1": f1_score(te[y], p, average="macro", zero_division=0),
                        "weighted_f1": f1_score(te[y], p, average="weighted", zero_division=0),
                        "kappa": cohen_kappa_score(te[y], p), "mcc": matthews_corrcoef(te[y], p),
                        "precision": P.tolist(), "recall": R.tolist(), "f1": F.tolist(), "support": S.tolist(),
                        "confusion": confusion_matrix(te[y], p).tolist()}
        fig[m][task] = out[task][m]["macro_f1"]
        print(task, m, round(out[task][m]["accuracy"], 4), round(out[task][m]["macro_f1"], 4))
save_json(out, "r9_full_metrics.json")
plot_r9(fig)
