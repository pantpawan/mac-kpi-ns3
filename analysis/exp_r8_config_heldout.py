"""R8 - Generalisation to unseen configurations.
(a) Unseen pairs: 5-fold GroupKFold over the 100 (N, L) pairs, shuffled with seed 2026 (all standards and
    seeds of a pair held out together). Without shuffling, GroupKFold assigns equal-sized groups in sorted
    order, which here withholds whole load levels, a different and harder question; it is run separately as (b).
(b) Unseen loads: 5 folds, each holding out two load levels (L, L + 50 points) for every N, standard and seed.
(c) Unseen densities: train on N <= 40, test on N in {45, 50}.
All compared with the run-wise split (seed 5). All three tasks, all five models.
Outputs: results/r8_config_heldout.json, paper_figures/figR8_config_heldout.png"""
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score
from common import load_dataset, make_model, features_for, runwise_split, TASKS, MODELS, SEED, save_json
from plots import plot_r8

df = load_dataset()
out = {}
for task, y in TASKS.items():
    X = features_for(task); out[task] = {}
    tr, te = runwise_split(df)
    pairs = df["nl_pair"].values
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(df, groups=pairs))
    pct = (df["load"] * 100).round().astype(int).to_numpy()
    load_folds = [(np.where(~np.isin(pct, h))[0], np.where(np.isin(pct, h))[0]) for h in ([10 * i, 10 * i + 50] for i in range(1, 6))]
    for m in MODELS:
        r = {}
        mdl = make_model(m, task).fit(tr[X], tr[y]); p = mdl.predict(te[X])
        r["runwise"] = 100 * accuracy_score(te[y], p); r["runwise_macro_f1"] = f1_score(te[y], p, average="macro")
        for key, fs in [("unseen_nl", folds), ("unseen_load", load_folds)]:
            accs, mf1 = [], []
            for a, b in fs:
                p = make_model(m, task).fit(df.iloc[a][X], df.iloc[a][y]).predict(df.iloc[b][X])
                accs.append(100 * accuracy_score(df.iloc[b][y], p)); mf1.append(f1_score(df.iloc[b][y], p, average="macro"))
            r[f"{key}_folds"] = accs
            r[f"{key}_mean"], r[f"{key}_sd"] = float(np.mean(accs)), float(np.std(accs, ddof=1))
            r[f"{key}_macro_f1"] = float(np.mean(mf1))
        trn, tst = df[df.n_sta <= 40], df[df.n_sta >= 45]
        mdl = make_model(m, task).fit(trn[X], trn[y]); p = mdl.predict(tst[X])
        r["unseen_density"] = 100 * accuracy_score(tst[y], p); r["unseen_density_macro_f1"] = f1_score(tst[y], p, average="macro")
        out[task][m] = r
        print(task, m, {k: round(v, 3) for k, v in r.items() if not isinstance(v, list)})
out["design"] = {"interpolation_folds": 5, "pairs_per_fold": 20, "extrapolation_train": "N<=40", "extrapolation_test": "N in {45,50}",
                 "n_obs_density_test": int((df.n_sta >= 45).sum()), "n_obs_density_train": int((df.n_sta <= 40).sum())}
save_json(out, "r8_config_heldout.json")
plot_r8(out["throughput"])
