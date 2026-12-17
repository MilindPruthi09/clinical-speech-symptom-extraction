# Dataset files

- `training.csv` — 4,920 rows × 131 binary symptom features + `prognosis`
  (41 conditions, 120 rows each, but only 304 unique symptom vectors).
- `testing.csv` — 41 rows, identical cleaned schema. **Not an independent
  test set:** all 41 vectors already appear in `training.csv`.

These are cleaned copies of the original prototype's `Training.csv` /
`Testing.csv`. Only those two data files were carried over. Cleaning is
deterministic and documented in `src/clinical_speech/data.py` and the main
README: unnamed/empty columns removed, column names normalised, misspelled
feature/label names corrected via explicit maps, duplicated
`fluid_overload` columns merged by logical OR (132 raw symptom columns →
131 features), labels stripped/whitespace-collapsed, values validated 0/1.

Do not add recordings, transcripts, or personal data to this folder.
Dataset licensing is separate from the code licence; see the main README.
