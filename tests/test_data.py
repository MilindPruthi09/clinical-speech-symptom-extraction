import pandas as pd

from clinical_speech.data import clean_frame, deduplicate, vector_groups


def test_clean_frame_merges_duplicate_fluid_overload_and_strips_labels():
    raw = pd.DataFrame(
        {
            "itching": [1, 0],
            "fluid_overload": [0, 1],
            "fluid_overload.1": [1, 0],
            "spotting_ urination": [0, 1],
            "prognosis": [" Diabetes ", "Hypertension "],
            "Unnamed: 133": [None, None],
        }
    )
    cleaned = clean_frame(raw)
    assert "fluid_overload.1" not in cleaned.columns
    assert cleaned["fluid_overload"].tolist() == [1, 1]
    assert "spotting_urination" in cleaned.columns
    assert cleaned["prognosis"].tolist() == ["Diabetes", "Hypertension"]


def test_deduplicate_and_vector_groups(synthetic_frame):
    deduped = deduplicate(synthetic_frame)
    assert len(deduped) == 6
    groups = vector_groups(synthetic_frame)
    assert groups.nunique() == 6


def test_clean_frame_corrects_label_and_feature_misspellings():
    raw = pd.DataFrame(
        {
            "cold_hands_and_feets": [1, 0, 0],
            "scurring": [0, 1, 0],
            "dischromic _patches": [0, 0, 1],
            "prognosis": [
                "Peptic ulcer diseae",
                "(vertigo) Paroymsal  Positional Vertigo",
                "hepatitis A",
            ],
        }
    )
    cleaned = clean_frame(raw)
    assert "cold_hands_and_feet" in cleaned.columns
    assert "scarring" in cleaned.columns
    assert "dyschromic_patches" in cleaned.columns
    assert cleaned["prognosis"].tolist() == [
        "Peptic ulcer disease",
        "(vertigo) Paroxysmal Positional Vertigo",
        "Hepatitis A",
    ]
