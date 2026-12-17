"""Dataset loading and deterministic cleaning.

The source files are the widely mirrored Training.csv and Testing.csv tables
used by the original prototype (132 raw symptom columns, 41 conditions).
Cleaning is deliberately narrow and documented so the served vocabulary is
stable, and yields 131 symptom features:

* unnamed/empty columns are removed (Testing.csv has an empty
  ``Unnamed: 133`` column);
* column names are stripped, lower-cased, and whitespace around/inside
  underscores is normalised (for example ``spotting_ urination`` becomes
  ``spotting_urination`` and ``foul_smell_of urine`` becomes
  ``foul_smell_of_urine``);
* a small explicit map corrects misspelled feature names (for example
  ``cold_hands_and_feets`` -> ``cold_hands_and_feet`` and ``scurring`` ->
  ``scarring``); see ``FEATURE_CORRECTIONS``;
* the duplicated ``fluid_overload`` / ``fluid_overload.1`` columns are merged
  with a logical OR into one ``fluid_overload`` feature (the first column is
  all-zero in the source; the second carries the positives);
* condition labels are stripped, internal whitespace is collapsed, and a
  small explicit map corrects misspellings (for example
  ``Peptic ulcer diseae`` -> ``Peptic ulcer disease``); see
  ``LABEL_CORRECTIONS``;
* symptom values are coerced to integer 0/1 and validated.

No rows are silently discarded by :func:`clean_frame`.  Deduplication is a
separate, explicit step used for model fitting and evaluation.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

TARGET_COLUMN = "prognosis"

# Explicit, reviewed renames.  Keys are names after _normalise_column().
FEATURE_CORRECTIONS = {
    "cold_hands_and_feets": "cold_hands_and_feet",
    "swollen_extremeties": "swollen_extremities",
    "swelled_lymph_nodes": "swollen_lymph_nodes",
    "dischromic_patches": "dyschromic_patches",
    "scurring": "scarring",
    "distention_of_abdomen": "distension_of_abdomen",
    "toxic_look_(typhos)": "toxic_look_typhos",
}

# Keys are labels after stripping and collapsing internal whitespace.  The
# vertigo label appears with double spacing in Training.csv and single
# spacing in Testing.csv; collapsing whitespace makes both hit the same key.
LABEL_CORRECTIONS = {
    "(vertigo) Paroymsal Positional Vertigo": (
        "(vertigo) Paroxysmal Positional Vertigo"
    ),
    "Dimorphic hemmorhoids(piles)": "Dimorphic hemorrhoids (piles)",
    "Osteoarthristis": "Osteoarthritis",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "hepatitis A": "Hepatitis A",
}


def _normalise_column(name: object) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"\s*_\s*", "_", text)
    text = re.sub(r"\s+", "_", text)
    return text


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of a raw Training/Testing frame."""
    data = frame.copy()

    # Remove unnamed or entirely empty columns (Testing.csv has Unnamed: 133).
    keep = []
    for column in data.columns:
        normalised = _normalise_column(column)
        if normalised.startswith("unnamed") or normalised == "":
            continue
        if data[column].isna().all():
            continue
        keep.append(column)
    data = data.loc[:, keep].copy()
    data.columns = [
        FEATURE_CORRECTIONS.get(_normalise_column(column), _normalise_column(column))
        for column in data.columns
    ]

    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset is missing target column {TARGET_COLUMN!r}")

    # pandas renames a second fluid_overload header to fluid_overload.1.
    duplicate = "fluid_overload.1"
    if duplicate in data.columns:
        if "fluid_overload" in data.columns:
            left = pd.to_numeric(data["fluid_overload"], errors="coerce").fillna(0)
            right = pd.to_numeric(data[duplicate], errors="coerce").fillna(0)
            data["fluid_overload"] = ((left > 0) | (right > 0)).astype(int)
        else:
            data = data.rename(columns={duplicate: "fluid_overload"})
        data = data.drop(columns=[duplicate], errors="ignore")

    # Any other duplicated normalised names are merged by OR for symptoms.
    if data.columns.duplicated().any():
        target = data[TARGET_COLUMN]
        features = data.drop(columns=[TARGET_COLUMN])
        features = features.T.groupby(level=0, sort=False).max().T
        data = pd.concat([features, target.rename(TARGET_COLUMN)], axis=1)

    feature_columns = [c for c in data.columns if c != TARGET_COLUMN]
    for column in feature_columns:
        values = pd.to_numeric(data[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"Non-numeric symptom values in column {column!r}")
        unique = set(values.unique().tolist())
        if not unique.issubset({0, 1}):
            raise ValueError(
                f"Symptom column {column!r} must contain only 0/1; got {sorted(unique)}"
            )
        data[column] = values.astype(int)

    labels = data[TARGET_COLUMN].astype(str).str.strip()
    labels = labels.str.replace(r"\s+", " ", regex=True)
    data[TARGET_COLUMN] = labels.replace(LABEL_CORRECTIONS)
    if (data[TARGET_COLUMN] == "").any():
        raise ValueError("Dataset contains blank condition labels")

    # Stable column order: symptoms in source order, target last.
    data = data[[*feature_columns, TARGET_COLUMN]].reset_index(drop=True)
    return data


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load and clean one dataset CSV."""
    return clean_frame(pd.read_csv(path))


def feature_columns(data: pd.DataFrame) -> list[str]:
    return [column for column in data.columns if column != TARGET_COLUMN]


def deduplicate(data: pd.DataFrame) -> pd.DataFrame:
    """Return one row per unique symptom-vector/condition pair.

    In the source training table the same vector always has the same label;
    including the label in the key makes that assumption explicit and safe.
    """
    return data.drop_duplicates().reset_index(drop=True)


def vector_groups(data: pd.DataFrame) -> pd.Series:
    """Stable hash group for each symptom vector, ignoring the label."""
    features = feature_columns(data)
    hashes = []
    for row in data[features].itertuples(index=False, name=None):
        payload = bytes(int(value) for value in row)
        hashes.append(hashlib.sha256(payload).hexdigest())
    return pd.Series(hashes, index=data.index, name="vector_group")


def dataset_summary(data: pd.DataFrame) -> dict[str, int]:
    features = feature_columns(data)
    return {
        "rows": int(len(data)),
        "symptom_features": int(len(features)),
        "conditions": int(data[TARGET_COLUMN].nunique()),
        "unique_symptom_vectors": int(data[features].drop_duplicates().shape[0]),
        "unique_vector_label_pairs": int(data.drop_duplicates().shape[0]),
    }
