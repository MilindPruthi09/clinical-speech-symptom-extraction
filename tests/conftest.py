import sys
from pathlib import Path

import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))


@pytest.fixture()
def synthetic_frame() -> pd.DataFrame:
    rows = []
    patterns = {
        "Fungal infection": {"itching": 1, "skin_rash": 1, "high_fever": 0, "cough": 0, "fluid_overload": 0},
        "Common cold": {"itching": 0, "skin_rash": 0, "high_fever": 1, "cough": 1, "fluid_overload": 0},
        "Allergy": {"itching": 1, "skin_rash": 0, "high_fever": 0, "cough": 1, "fluid_overload": 0},
    }
    for label, pattern in patterns.items():
        for _ in range(8):
            rows.append({**pattern, "prognosis": label})
            variant = dict(pattern)
            variant["fluid_overload"] = 1
            rows.append({**variant, "prognosis": label})
    return pd.DataFrame(rows)


@pytest.fixture()
def synthetic_data_dir(tmp_path, synthetic_frame):
    synthetic_frame.to_csv(tmp_path / "training.csv", index=False)
    synthetic_frame.drop_duplicates().to_csv(tmp_path / "testing.csv", index=False)
    return tmp_path
