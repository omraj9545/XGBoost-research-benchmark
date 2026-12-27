"""Shared helper functions for the HIGGS / XGBoost analysis notebooks.

All paths resolve from PROJECT_ROOT so notebooks run without YAML or CLI wrappers.
"""
from pathlib import Path
import threading
import time

import pandas as pd
import psutil
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "HIGGS.csv.gz"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"

# Raw HIGGS.csv.gz has no header row: 1 label column + 28 detector/physics features.
HIGGS_COLUMNS = [
    "label",
    "lepton_pT", "lepton_eta", "lepton_phi",
    "missing_energy_magnitude", "missing_energy_phi",
    "jet_1_pt", "jet_1_eta", "jet_1_phi", "jet_1_b_tag",
    "jet_2_pt", "jet_2_eta", "jet_2_phi", "jet_2_b_tag",
    "jet_3_pt", "jet_3_eta", "jet_3_phi", "jet_3_b_tag",
    "jet_4_pt", "jet_4_eta", "jet_4_phi", "jet_4_b_tag",
    "m_jj", "m_jjj", "m_lv", "m_jlv", "m_bb", "m_wbb", "m_wwbb",
]


def load_higgs(sample_size: int | None = None, path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load HIGGS rows and return (features DataFrame, integer label Series)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"HIGGS dataset not found at: {path}")
    df = pd.read_csv(path, header=None, names=HIGGS_COLUMNS, nrows=sample_size)
    return df.drop(columns=["label"]), df["label"].astype(int)


def split_data(X, y, test_size: float = 0.2, random_state: int = 42) -> tuple:
    """Create a reproducible stratified train/test split."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


class PeakMemoryTracker:
    """Poll current process RSS in a daemon thread to estimate peak RAM in MB."""

    def __init__(self, interval: float = 0.005):
        self.interval = interval
        self._process = psutil.Process()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_mb = 0.0

    def _poll(self) -> None:
        while not self._stop_event.is_set():
            self.peak_mb = max(self.peak_mb, self._process.memory_info().rss / (1024 ** 2))
            self._stop_event.wait(self.interval)

    def start(self) -> None:
        self._stop_event.clear()
        self.peak_mb = self._process.memory_info().rss / (1024 ** 2)
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self.peak_mb = max(self.peak_mb, self._process.memory_info().rss / (1024 ** 2))
        return self.peak_mb


def evaluate_model(model, X_train, X_test, y_train, y_test, model_name: str = "") -> dict:
    """Fit a model, time train/predict/proba, track peak RSS, and compute metrics."""
    memory_before_mb = psutil.Process().memory_info().rss / (1024 ** 2)
    tracker = PeakMemoryTracker()
    tracker.start()
    t0 = time.perf_counter()
    try:
        model.fit(X_train, y_train)
    finally:
        train_time_sec = time.perf_counter() - t0
        peak_memory_mb = tracker.stop()

    t1 = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = y_pred
    proba_time_sec = time.perf_counter() - t2

    return {
        "model": model_name or type(model).__name__,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_score)),
        "train_time_sec": float(train_time_sec),
        "predict_time_sec": float(predict_time_sec),
        "proba_time_sec": float(proba_time_sec),
        "memory_before_mb": float(memory_before_mb),
        "peak_memory_mb": float(peak_memory_mb),
        "memory_delta_mb": float(max(0.0, peak_memory_mb - memory_before_mb)),
    }


def save_table(df: pd.DataFrame, filename: str) -> Path:
    """Save a DataFrame as a CSV under results/tables/ without the index."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TABLES_DIR / filename
    df.to_csv(out_path, index=False)
    return out_path


def plot_path(relative_path: str) -> Path:
    """Create parent folders under results/plots/ and return the target Path."""
    out_path = PLOTS_DIR / relative_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return out_path
