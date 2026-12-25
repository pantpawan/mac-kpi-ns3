"""Write the LaTeX tables of the paper from results/*.json, so that no number is typed by hand.
Output: results/tables.tex (one block per table)."""
import json, os
from common import RESULTS, MODELS, TASKS

J = {k: json.load(open(os.path.join(RESULTS, k + ".json"))) for k in
     ["main_benchmark", "r9_full_metrics", "r8_config_heldout", "r11_uniform_tuning", "ablation", "cross_standard", "r12_latency"]}
NAME = {"LR": "Logistic regression", "Majority": "Majority class"}
T = list(TASKS); out = []


def block(name, rows):
    out.append(f"%% {name}\n" + "\n".join(" & ".join(r) + r" \\" for r in rows))


ms = MODELS + ["LR", "Majority"]
block("full metrics: per task accuracy, macro-F1, kappa", [[NAME.get(m, m)] + [x for t in T for x in (
    f"{J['main_benchmark'][t][m]['accuracy']:.1f}", f"{J['r9_full_metrics'][t][m]['macro_f1']:.3f}",
    f"{J['r9_full_metrics'][t][m]['kappa']:.3f}")] for m in ms])
block("test-seed rotation", [[NAME.get(m, m)] + [f"{J['main_benchmark'][t][m]['rotation_mean']:.1f} $\\pm$ {J['main_benchmark'][t][m]['rotation_sd']:.1f}" for t in T] for m in ms])
R8 = J["r8_config_heldout"]
block("held-out configurations", [[t.replace("_", " "), m, f"{R8[t][m]['runwise']:.1f}",
      f"{R8[t][m]['unseen_nl_mean']:.1f} $\\pm$ {R8[t][m]['unseen_nl_sd']:.1f}",
      f"{R8[t][m]['unseen_load_mean']:.1f} $\\pm$ {R8[t][m]['unseen_load_sd']:.1f}", f"{R8[t][m]['unseen_density']:.1f}"] for t in T for m in MODELS])
A = J["ablation"]; S = ["all", "config", "symptoms", "radio", "config+radio"]
block("ablation, accuracy", [[t.replace("_", " "), m] + [f"{A[t][m][s]['accuracy']:.1f}" for s in S] for t in T for m in MODELS])
C = J["cross_standard"]
block("leave one standard out, accuracy (macro-F1)", [[t.replace("_", " "), m] + [f"{C[t][m][s]['accuracy']:.1f} ({C[t][m][s]['macro_f1']:.2f})" for s in ("n", "ac", "ax")] for t in T for m in MODELS])
R = J["r11_uniform_tuning"]
block("tuning", [[t.replace("_", " "), m, f"{R[t][m]['paper']:.1f}", f"{R[t][m]['uniform']:.1f}", f"{R[t][m]['uniform'] - R[t][m]['paper']:+.1f}",
      "; ".join(f"{k}={v}" for k, v in R[t][m]["best_params"].items())] for t in T for m in MODELS])
L = J["r12_latency"]
block("latency", [[m, f"{L[m]['batch_ms']:.2g}", f"{L[m]['single_ms']:.3g}", f"{L[m]['single_p95_ms']:.3g}", f"{L[m]['size_kb']:,.0f}",
      f"{J['main_benchmark']['throughput'][m]['fit_s']:.2f}"] for m in MODELS])
open(os.path.join(RESULTS, "tables.tex"), "w").write("\n\n".join(out) + "\n")
print("\n\n".join(out))
