"""R12 - Inference cost without batch amortisation, plus model size.
For each throughput model: (a) batch-amortised latency = time to predict the full test set / n,
median of 20 repeats; (b) single-sample latency = median of 2,000 one-row predict() calls after 200
warm-up calls (time.perf_counter_ns); (c) serialized model size (pickle, kB).
Run the same script on access-point-class hardware (e.g. an ARM board) to obtain embedded figures.
Outputs: results/r12_latency.json, paper_figures/figR12_latency.png"""
import pickle, platform, time
import numpy as np, sklearn
from common import load_dataset, make_model, features_for, runwise_split, MODELS, save_json
from plots import plot_r12

df = load_dataset(); tr, te = runwise_split(df); task, y = "throughput", "y_thr"; X = features_for(task)
Xte = te[X].to_numpy(); rng = np.random.default_rng(2026)
out = {"platform": {"machine": platform.machine(), "processor": platform.processor(), "python": platform.python_version(),
                    "sklearn": sklearn.__version__}}
for m in MODELS:
    mdl = make_model(m, task).fit(tr[X].to_numpy(), tr[y])
    if hasattr(mdl, "n_jobs"):
        mdl.set_params(n_jobs=1)
    batch = []
    for _ in range(20):
        t = time.perf_counter_ns(); mdl.predict(Xte); batch.append((time.perf_counter_ns() - t) / len(Xte) / 1e6)
    rows = Xte[rng.integers(0, len(Xte), 2200)]
    single = []
    for i, r in enumerate(rows):
        t = time.perf_counter_ns(); mdl.predict(r.reshape(1, -1)); dt = (time.perf_counter_ns() - t) / 1e6
        if i >= 200:
            single.append(dt)
    out[m] = {"batch_ms": float(np.median(batch)), "single_ms": float(np.median(single)),
              "single_p95_ms": float(np.percentile(single, 95)), "size_kb": len(pickle.dumps(mdl)) / 1024}
    print(m, out[m])
save_json(out, "r12_latency.json")
plot_r12(out)
