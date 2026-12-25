"""Shared definitions: labels, features, models and splits (manuscript Sections 3-4)."""
import glob, os, json
import numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Override with environment variables, e.g. for a pilot run in another folder.
DATA = os.environ.get("MACKPI_DATA", os.path.join(ROOT, "data"))
RESULTS = os.environ.get("MACKPI_RESULTS", os.path.join(ROOT, "results"))
FIGS = os.environ.get("MACKPI_FIGS", os.path.join(ROOT, "paper_figures"))
RSSI_THRESHOLD_DBM = -88.0  # outlier rule (manuscript Sec. 3.1.2)
SEED = 2026
N_JOBS = int(os.environ.get("MACKPI_JOBS", os.cpu_count() or 1))

FEATURES = ["n_sta", "load", "beacon_ms", "cw_mean", "rssi_dbm", "snr_db",
            "retx_per_sta", "coll_per_sta", "cu_pct"]
TASKS = {"throughput": "y_thr", "collision": "y_coll", "packet_loss": "y_loss"}
MODELS = ["SVM", "DT", "RF", "ANN", "KNN"]
BASELINES = ["LR", "Majority"]
EXTENDED = MODELS + ["HGB", "LR"]   # exp_r13 to exp_r18 (manuscript Section 4.3)
SYMPTOMS = ["cw_mean", "retx_per_sta", "coll_per_sta", "cu_pct"]
CONFIG = ["n_sta", "load"]
RADIO = ["rssi_dbm", "snr_db"]
# "tuned" (default): use results/tuned_params.json written by exp_r11_uniform_tuning.py.
# "manuscript": use the fixed hyperparameters of manuscript Table 5.
PARAM_SET = os.environ.get("MACKPI_PARAMS", "tuned")


def features_for(task):
    """Collision Count is excluded for the collision task (manuscript Sec. 3.1.3)."""
    return [f for f in FEATURES if not (task == "collision" and f == "coll_per_sta")]


def label(df):
    df = df.copy()
    df["y_thr"] = pd.cut(df["thr_frac"], [-np.inf, 0.30, 0.70, np.inf], labels=[0, 1, 2], right=False).astype(int)
    df["y_coll"] = (df["coll_per_sta"] >= 5).astype(int)        # < 5 events/s = low
    df["y_loss"] = pd.cut(df["loss_rate"], [-np.inf, 0.01, 0.05, np.inf], labels=[0, 1, 2], right=True).astype(int)
    df["config"] = df["standard"] + "_N" + df["n_sta"].astype(str) + "_L" + (df["load"] * 100).round().astype(int).astype(str)
    df["nl_pair"] = "N" + df["n_sta"].astype(str) + "_L" + (df["load"] * 100).round().astype(int).astype(str)
    df["run"] = df["config"] + "_S" + df["seed"].astype(str)
    return df


def load_dataset(path=None):
    path = path or os.path.join(DATA, "dataset.csv")
    return pd.read_csv(path)


def tuned_params(task, name):
    path = os.path.join(RESULTS, "tuned_params.json")
    if PARAM_SET != "tuned" or not os.path.exists(path):
        return {}
    with open(path) as f:
        p = json.load(f).get(task, {}).get(name, {})
    return {k: tuple(v) if isinstance(v, list) else v for k, v in p.items()}


def hgb_params(task):
    path = os.path.join(RESULTS, "tuned_hgb.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f).get(task, {})


def run_bootstrap(runs, stat, B=2000, seed=SEED):
    """Resample whole runs with replacement; stat(idx) -> scalar or vector. Returns point, lo, hi, p (two-sided vs 0)."""
    uniq = np.unique(runs); idx = [np.where(runs == r)[0] for r in uniq]; rng = np.random.default_rng(seed)
    b = np.array([stat(np.concatenate([idx[i] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(B)])
    pt = np.asarray(stat(np.arange(len(runs))), float)
    p = np.minimum(1, 2 * (np.minimum((b <= 0).sum(0), (b >= 0).sum(0)) + 1) / (B + 1))
    return {"point": pt.tolist(), "lo": np.percentile(b, 2.5, axis=0).tolist(), "hi": np.percentile(b, 97.5, axis=0).tolist(), "p": p.tolist()}


def make_model(name, task="throughput", params=None):
    """Tuned hyperparameters when available, else manuscript Table 5; params overrides both.
    No model uses class weights, so all five see the same objective."""
    p = tuned_params(task, name) if params is None else dict(params)
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=p.get("C", 10), gamma=p.get("gamma", 0.05)))
    if name == "DT":
        return DecisionTreeClassifier(max_depth=p.get("max_depth", 6), criterion="gini",
                                      min_samples_leaf=p.get("min_samples_leaf", 5), random_state=SEED)
    if name == "RF":
        return RandomForestClassifier(n_estimators=p.get("n_estimators", 250), max_features=p.get("max_features", "sqrt"),
                                      n_jobs=N_JOBS, random_state=SEED)
    if name == "ANN":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=p.get("hidden", (64,)), activation="relu",
                                                             solver="adam", alpha=p.get("alpha", 3e-4), max_iter=1000,
                                                             random_state=SEED))
    if name == "KNN":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=p.get("k", 11),
                                                                    weights=p.get("weights", "uniform"), algorithm="brute"))
    if name == "HGB":   # tuned by exp_r13_boosting.py (results/tuned_hgb.json)
        p = p or hgb_params(task)
        return HistGradientBoostingClassifier(learning_rate=p.get("learning_rate", 0.1), max_leaf_nodes=p.get("max_leaf_nodes", 31),
                                              min_samples_leaf=p.get("min_samples_leaf", 20), max_iter=p.get("max_iter", 200),
                                              early_stopping=False, random_state=SEED)
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=10000))
    if name == "Majority":
        return DummyClassifier(strategy="most_frequent")
    raise ValueError(name)


def runwise_split(df):
    """Main experiment: seeds 1-4 train, seed 5 test."""
    return df[df.seed <= 4], df[df.seed == 5]


def save_json(obj, name):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2, default=float)
