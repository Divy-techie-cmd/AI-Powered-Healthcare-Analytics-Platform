from pathlib import Path
import numpy as np
import pandas as pd

TASK = "c"
TARGET = "high_risk"
FEATURES = {'age': (18, 90, 2), 'systolic_bp': (90, 200, 2), 'glucose': (70, 250, 2), 'exercise_hours': (0, 10, -2)}  # name: (low, high, weight)
PATH = Path(__file__).resolve().parents[1] / "data" / "dataset.csv"


def generate(n=800, seed=47):
    rng = np.random.default_rng(seed)
    df, score = pd.DataFrame(), np.zeros(n)
    for name, (low, high, weight) in FEATURES.items():
        unit = rng.beta(2, 2, n)
        values = low + unit * (high - low)
        whole = isinstance(low, int) and isinstance(high, int)
        df[name] = values.round(0 if whole else 3)
        score += weight * (unit - 0.5)
    score += rng.normal(0, 0.5, n)
    if TASK == "c":
        df[TARGET] = (score > np.median(score)).astype(int)
    else:
        df[TARGET] = (50 + 8 * score).round(2)
    PATH.parent.mkdir(exist_ok=True)
    df.to_csv(PATH, index=False)
    return df
