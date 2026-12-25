"""Feature ablation and cross-standard transfer (run-wise split / leave-one-standard-out).
Feature sets: all; configuration inputs only (N, load); symptom counters only (CW, retransmissions,
collisions, channel utilisation); radio only (RSSI, SNR); all without symptoms.
Outputs: results/ablation.json, results/cross_standard.json"""
from sklearn.metrics import accuracy_score, f1_score
from common import load_dataset, make_model, features_for, runwise_split, TASKS, MODELS, SYMPTOMS, CONFIG, RADIO, save_json

df = load_dataset(); tr, te = runwise_split(df); ab, cs = {}, {}
for task, y in TASKS.items():
    full = features_for(task)
    sets = {"all": full, "config": CONFIG, "symptoms": [f for f in SYMPTOMS if f in full], "radio": RADIO, "config+radio": CONFIG + RADIO}
    ab[task], cs[task] = {}, {}
    for m in MODELS:
        ab[task][m], cs[task][m] = {}, {}
        for k, X in sets.items():
            p = make_model(m, task).fit(tr[X], tr[y]).predict(te[X])
            ab[task][m][k] = {"accuracy": 100 * accuracy_score(te[y], p), "macro_f1": f1_score(te[y], p, average="macro", zero_division=0)}
        for s in ["n", "ac", "ax"]:
            a, b = df[df.standard != s], df[df.standard == s]
            p = make_model(m, task).fit(a[full], a[y]).predict(b[full])
            cs[task][m][s] = {"accuracy": 100 * accuracy_score(b[y], p), "macro_f1": f1_score(b[y], p, average="macro", zero_division=0)}
        print(task, m, {k: round(v["accuracy"], 1) for k, v in ab[task][m].items()}, {k: round(v["accuracy"], 1) for k, v in cs[task][m].items()}, flush=True)
save_json(ab, "ablation.json"); save_json(cs, "cross_standard.json")
