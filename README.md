# Clinical Speech Symptom Extraction

A clean, research-prototype rebuild of a speech/text symptom-extraction
project. It accepts typed symptoms or optional voice input, transparently
extracts recognised symptoms with rule-based matching, excludes negated
mentions, and ranks conditions from a small public symptom dataset.

> **Medical disclaimer:** This is a research and education prototype only. It
> is **not a medical device, not a diagnosis, and not a substitute for
> qualified medical advice**. Model scores are rankings inside this
> prototype, not clinical probabilities or risk estimates. Seek qualified
> medical care for symptoms or health concerns.

## What this project is — and is not

**It demonstrates:**

- Transparent symptom extraction from plain language, including lay synonyms
  and negation handling ("no fever" is reported as negated and excluded).
- A top-3 condition ranking with recognised and negated symptoms shown to
  the user, so every prediction can be inspected.
- Leakage-aware evaluation that accounts for the dataset's repeated and
  near-duplicate symptom vectors.
- Optional browser recording/upload with temporary-file transcription and
  explicit privacy wording.
- No database, no name/email collection, no stored recordings, and no
  hardcoded credentials.

**It does not claim** transfer learning, NVIDIA NeMo, spaCy NER, or a trained
clinical language model. Speech transcription, when used, is the
SpeechRecognition library's Google recognizer. Symptom extraction is
rule-based and inspectable. The dataset is a small, synthetic-looking table,
so performance numbers here say nothing about clinical validity (see
[Evaluation](#evaluation) and [Limitations](#limitations)).

## How it works

```text
Typed text ───────────────────────────────┐
                                          ├─> SymptomExtractor
Optional recording/upload -> ffmpeg ->    │    - longest phrase matching
Google speech transcription -> transcript ┘    - lay synonyms
                                               - negation detection
                                                        |
                                                        v
                                               Binary symptom vector
                                               (131 features, 0/1)
                                                        |
                                                        v
                                      Logistic regression trained once
                                      at startup on 304 unique vectors
                                                        |
                                                        v
                                  Top-3 conditions + model scores
```

Request flow for the main path:

1. The browser sends `POST /api/predict` with JSON `{"text": "..."}`.
2. `app.py` validates the payload (must be a JSON object with a non-empty
   `text` string of at most 5,000 characters).
3. `SymptomExtractor.extract()` returns recognised symptoms, negated
   symptoms, and the exact phrases that matched.
4. If nothing is recognised, the API returns **HTTP 422** with an
   explanation instead of guessing from an all-zero vector.
5. Otherwise `SymptomModel.predict_top_k()` builds the binary vector, runs
   the already-trained model, and returns the top three conditions with
   model scores, plus the disclaimer.

The model is trained **once at startup**, not per request. There is no
database and nothing is persisted between requests.

## Codebase guide

Every file in the repository, and what it does:

```text
clinical-speech-symptom-extraction/
├── app.py                        # Flask entry point and HTTP routes
├── src/clinical_speech/
│   ├── __init__.py               # Package marker / module list
│   ├── data.py                   # Dataset loading + deterministic cleaning
│   ├── extraction.py             # Rule-based symptom extraction
│   ├── model.py                  # Candidate models + top-k prediction
│   ├── evaluation.py             # Leakage-aware grouped evaluation
│   └── transcription.py          # Optional ffmpeg + Google transcription
├── templates/index.html          # Single-page UI (Jinja template)
├── static/
│   ├── css/app.css               # Page styling (no framework)
│   └── js/app.js                 # Browser logic: predict, record, upload
├── data/
│   ├── training.csv              # Cleaned training table (4,920 rows)
│   ├── testing.csv               # Cleaned testing table (41 rows, see caveat)
│   └── README.md                 # Dataset schema notes
├── reports/evaluation.json       # Machine-readable evaluation results
├── scripts/
│   ├── evaluate.py               # Runs evaluation, writes reports/evaluation.json
│   └── verify.py                 # Dataset/overlap/extraction/model checks
├── tests/                        # pytest suite (17 tests, no network needed)
├── requirements.txt              # Runtime dependencies
├── requirements-dev.txt          # Runtime + pytest
├── .env.example                  # Example configuration (no real secrets)
├── .gitignore / .dockerignore    # Keep recordings, caches, .env out of Git
├── Dockerfile                    # Optional container image (installs ffmpeg)
└── LICENSE                       # MIT licence for the code (not the dataset)
```

### `app.py` — Flask entry point

- `create_app(config=None)` builds the Flask app: reads environment-based
  configuration, loads `data/training.csv`, trains the model once, builds
  the symptom extractor, and registers all routes. Tests call `create_app`
  with a temporary `DATA_DIR`, so the real dataset is not needed to test the
  API.
- Routes: `GET /` (UI), `GET /api/health`, `GET /api/symptoms`,
  `POST /api/predict`, `POST /api/transcribe`.
- JSON error handlers return consistent `{error, disclaimer}` payloads for
  API 404/405/413 responses.
- `main()` runs the development server with `HOST`/`PORT` from the
  environment and **debug off unless `FLASK_DEBUG` is explicitly true**.
- Importing `app.py` does not train a model or start a server. (Setting
  `CREATE_APP_ON_IMPORT=true` exposes a module-level `app` for WSGI servers.)

### `src/clinical_speech/data.py` — loading and cleaning

- `clean_frame(frame)` applies the documented, deterministic cleaning
  described under [Dataset](#dataset) and validates that every symptom
  value is 0/1. It never silently drops rows.
- `load_csv(path)` reads a CSV and returns the cleaned frame. The app,
  scripts, and evaluation all load data through this one path, so the
  served vocabulary always matches the cleaned schema.
- `deduplicate(data)` returns one row per unique symptom-vector/label pair
  (304 rows from the 4,920-row training table). Training and evaluation use
  this deduplicated table.
- `vector_groups(data)` returns a stable SHA-256 hash of each symptom
  vector; evaluation groups by this hash so identical vectors cannot leak
  across cross-validation folds.
- `dataset_summary(data)` returns row/feature/condition/unique-vector
  counts used by `/api/health` and the UI footer.
- `FEATURE_CORRECTIONS` and `LABEL_CORRECTIONS` are the explicit,
  reviewed rename maps for misspelled symptom and condition names.

### `src/clinical_speech/extraction.py` — symptom extraction

- `SymptomExtractor(symptoms)` builds a phrase table from the dataset
  vocabulary (`skin_rash` → "skin rash") plus a reviewed lay-synonym map
  (`SYNONYMS`), for example:
  - "itchy" → `itching`
  - "throwing up" → `vomiting`
  - "short of breath" → `breathlessness`
  - "painful urination" → `burning_micturition`
  - "no appetite" → `loss_of_appetite` (a positive symptom, not a negation)
- `extract(text)` splits the text into clauses, normalises case and
  punctuation, and matches phrases **longest-first and non-overlapping**, so
  "pain behind the eyes" wins over any shorter overlapping phrase.
- Negation cues ("no", "not", "without", "denies", "don't", "negative",
  …) in a short window before a match — or "free"/"absent" just after it,
  as in "fever free" — mark that symptom as negated. Negated symptoms are
  returned separately and never sent to the classifier. If a symptom is
  mentioned both positively and negatively, the positive mention wins.
- The result (`ExtractionResult`) contains `recognised`, `negated`, and
  `matched_phrases` (which exact phrase produced each symptom), all of
  which the API returns for transparency.
- This is deliberately **not** a clinical NLP model: no spelling
  correction, no uncertainty handling ("maybe a fever" counts as fever),
  and negation scope is a simple window, so complex sentences can be
  misread. Those limits are stated rather than hidden.

### `src/clinical_speech/model.py` — models and prediction

- `candidate_models()` defines the six models compared in evaluation:
  decision tree (baseline, `min_samples_split=20`), random forest, extra
  trees, logistic regression, Bernoulli naive Bayes, and Complement naive
  Bayes. All use fixed random seeds where applicable.
- `DEFAULT_MODEL_NAME` is the served model and must match
  `selected_model` in `reports/evaluation.json`; `scripts/verify.py`
  checks that it does. It is currently `logistic_regression`.
- `SymptomModel.train(data, model_name)` fits the chosen estimator once on
  the deduplicated 304 unique vectors.
- `predict_top_k(recognised_symptoms, k=3)` validates the symptoms, builds
  the binary vector, normalises the estimator's scores, and returns the
  top-k `{condition, model_score}` pairs in descending order. It raises on
  empty/unknown symptoms rather than predicting from nothing.
- `DISCLAIMER` is the single source of the medical disclaimer text used by
  the UI and every API response.

### `src/clinical_speech/evaluation.py` — honest evaluation

- `evaluate_models(data)` deduplicates the training table, then runs
  `StratifiedGroupKFold` (5 folds) grouped by exact symptom-vector hash,
  with an explicit assertion that no vector group crosses a fold boundary.
- Every candidate model produces out-of-fold scores for all 304 unique
  vectors; accuracy, macro-F1, top-3 accuracy, log loss, and multiclass
  Brier score are computed from those out-of-fold predictions.
- It also quantifies the dataset's near-duplicate structure (nearest
  neighbour Hamming distances) so perfect-looking scores are not mistaken
  for clinical validity.
- The selected model is chosen by highest macro-F1, then top-3 accuracy,
  then lowest log loss.

### `src/clinical_speech/transcription.py` — optional voice input

- `find_ffmpeg()` uses `FFMPEG_PATH` if set (and pointing at a real file),
  otherwise looks for `ffmpeg` on `PATH`. No hardcoded Windows path.
- `transcribe_audio(bytes, filename)` writes the audio to a temporary
  directory, converts it to 16 kHz mono WAV with ffmpeg (60-second
  timeout), transcribes it with SpeechRecognition's Google recognizer, and
  deletes the temporary files on exit — including on failure.
- Every failure mode (no audio, missing ffmpeg, conversion failure,
  timeout, unintelligible speech, unreachable service) raises
  `TranscriptionError` with a user-facing message that suggests typing
  instead. The recognizer and ffmpeg runner are injectable, which is how
  the tests mock them without network or audio hardware.
- Privacy: audio **is sent to Google's speech service** for transcription.
  The UI says this before recording/upload. Typed text never leaves the
  local app.

### `templates/index.html` and `static/`

- `index.html` is the single page: disclaimer banner, symptom textarea
  with an example button, optional recording/upload controls with privacy
  wording, and a results section (recognised symptoms, negated symptoms,
  top-ranked conditions). It renders the served model name and dataset
  summary in the footer. Labels, `aria-live` status/results regions, and
  keyboard focus styles are included.
- `static/js/app.js` wires the page to the API: `predict()` posts the text
  and renders results or the 422 explanation; `transcribeBlob()` uploads
  recorded/uploaded audio and puts the transcript back into the textarea
  for review before predicting. Recording uses the browser `MediaRecorder`
  API and stops microphone tracks when recording ends. All result text is
  inserted with `textContent`, not `innerHTML`.
- `static/css/app.css` is plain CSS (no framework): cards, alert banner,
  buttons, responsive single-column layout under 640 px.

### `scripts/`

- `scripts/evaluate.py` loads `data/training.csv`, runs the grouped
  evaluation, prints a metrics table sorted by the selection rule, and
  writes `reports/evaluation.json`. Takes roughly 20 seconds, mostly the
  two 300-tree ensembles across five folds.
- `scripts/verify.py` is the quick sanity check: dataset shape
  (4,920 rows, 131 features, 41 conditions, 304 unique vectors), identical
  training/testing schemas, Testing.csv overlap (41/41 vectors), an
  extraction smoke test including negation, that the default model matches
  `reports/evaluation.json`, and a top-3 prediction with descending scores.
  Exits non-zero on any failure.

### `tests/`

17 pytest tests, no network/microphone/dataset download required
(`tests/conftest.py` builds a small synthetic frame and data directory):

- `test_data.py` — duplicate `fluid_overload` merging, label stripping,
  label/feature misspelling corrections, deduplication, vector groups.
- `test_extraction.py` — synonyms, negation (including contractions and
  "fever free"), "no appetite" as a positive symptom, longest-phrase
  matching, no-symptom text.
- `test_model_api.py` — top-k ordering/score bounds, empty/unknown symptom
  rejection, `/`, `/api/health`, `/api/symptoms`, prediction and 422
  behaviour, invalid payloads, API 404/405, transcribe-without-file.
- `test_transcription.py` — mocked transcription success, missing ffmpeg,
  ffmpeg failure, ffmpeg timeout, empty audio.
- `test_evaluation.py` — grouped evaluation runs on synthetic data and
  returns sane metric ranges for every candidate model.

## Dataset

Files:

- `data/training.csv` — 4,920 rows × 131 symptom features + `prognosis`
- `data/testing.csv` — 41 rows, same cleaned schema

The tables are the widely mirrored symptom/condition dataset used by the
original prototype: binary symptom indicators plus a `prognosis` condition
label (41 conditions, 120 training rows each). The CSVs in this repository
are cleaned copies of the original prototype's `Training.csv`/`Testing.csv`;
only those two data files were carried over — no old code, notebooks,
recordings, or credentials.

### Cleaning transformations

Applied deterministically by `src/clinical_speech/data.py` (the committed
CSVs already use the cleaned schema; `load_csv` re-applies the same rules
harmlessly):

1. Remove unnamed/entirely-empty columns (Testing.csv's empty
   `Unnamed: 133`).
2. Strip/lowercase column names and normalise whitespace, e.g.
   `spotting_ urination` → `spotting_urination`,
   `foul_smell_of urine` → `foul_smell_of_urine`.
3. Correct misspelled feature names via `FEATURE_CORRECTIONS`, e.g.
   `cold_hands_and_feets` → `cold_hands_and_feet`, `scurring` → `scarring`,
   `swollen_extremeties` → `swollen_extremities`,
   `dischromic _patches` → `dyschromic_patches`,
   `toxic_look_(typhos)` → `toxic_look_typhos`.
4. Merge the duplicated `fluid_overload` / `fluid_overload.1` columns with
   logical OR into one `fluid_overload` feature. The first column is
   all-zero in the source; the second carries the 114 training positives.
   This is why 132 raw symptom columns become **131 features**.
5. Strip condition labels, collapse internal whitespace, and correct
   misspellings via `LABEL_CORRECTIONS`, e.g. `Diabetes ` → `Diabetes`,
   `Peptic ulcer diseae` → `Peptic ulcer disease`,
   `(vertigo) Paroymsal  Positional Vertigo` →
   `(vertigo) Paroxysmal Positional Vertigo`, `hepatitis A` →
   `Hepatitis A`. After cleaning, training and testing label sets are
   identical.
6. Validate every symptom value is numeric 0/1. Rows are kept intact;
   deduplication is a separate, explicit step in training/evaluation.

### Dataset limitations

- **Highly duplicated:** 4,920 rows contain only **304 unique symptom
  vectors** (5–10 per condition).
- **Near-duplicate prototypes:** every unique vector has a same-condition
  neighbour differing by exactly one symptom, and connected components at
  Hamming distance ≤ 1 are exactly the 41 conditions. The data looks
  generated by toggling single symptoms on a per-condition prototype.
- **Testing.csv is not an independent test set:** all 41 of its vectors
  already appear in the training table. It is retained for provenance and
  overlap verification, never for headline performance claims.
- Not a representative clinical cohort: no demographics, severity,
  duration, examination findings, laboratory results, or outcomes. Some
  "symptom" columns are history/risk items (e.g. `family_history`,
  `receiving_blood_transfusion`).
- Dataset provenance/licensing is less clear than the code licence. The
  code is MIT-licensed; that licence does not relicense the dataset.
  Verify the original Kaggle source terms before redistributing the data
  beyond a portfolio/research context.

## Evaluation

Run:

```bash
python scripts/evaluate.py   # writes reports/evaluation.json (~20 s)
python scripts/verify.py     # fast dataset/model sanity checks
```

**Method.** Out-of-fold predictions on the 304 deduplicated
vector/label pairs using `StratifiedGroupKFold(n_splits=5)`, grouped by
exact symptom vector, so an identical vector can never be in both the
training and validation folds. A random row split would be meaningless
here: identical rows would leak across the split and inflate every metric.

**Verified results** (from `reports/evaluation.json`, reproduced by
`scripts/evaluate.py`):

| Model | Accuracy | Macro-F1 | Top-3 accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|---:|
| **Logistic regression (served)** | **1.0000** | **1.0000** | **1.0000** | **0.2995** | **0.0813** |
| Random forest | 1.0000 | 1.0000 | 1.0000 | 0.4302 | 0.1516 |
| Bernoulli naive Bayes | 0.9737 | 0.9664 | 1.0000 | 0.0823 | 0.0401 |
| Complement naive Bayes | 0.9737 | 0.9599 | 0.9934 | 1.0795 | 0.3693 |
| Extra trees | 0.9243 | 0.8975 | 0.9868 | 0.6049 | 0.2338 |
| Decision tree (baseline) | 0.5625 | 0.4958 | 0.6875 | 10.8683 | 0.5598 |

**How to read this honestly.** Logistic regression and random forest both
score perfectly out-of-fold; logistic regression is served because it wins
the selection rule (macro-F1, then top-3, then log loss) and is simpler
and faster than a 300-tree ensemble. Bernoulli naive Bayes has the best
probability metrics (log loss/Brier) but lower accuracy/F1. None of this
implies clinical performance: because every vector is a one-symptom variant
of a condition prototype, grouped CV here measures recognition of
synthetic prototype variants, not diagnosis of independent patients. The
decision tree's poor result also shows the original prototype's model
choice was weak even on its own data. Model scores are rankings, not
calibrated clinical probabilities.

## API

All responses include the medical `disclaimer`.

### `GET /api/health`

```json
{
  "status": "ok",
  "model": "logistic_regression",
  "dataset": {
    "rows": 4920,
    "symptom_features": 131,
    "conditions": 41,
    "unique_symptom_vectors": 304,
    "unique_vector_label_pairs": 304
  },
  "disclaimer": "Research prototype only — not a medical device and not a diagnosis. ..."
}
```

### `GET /api/symptoms`

Returns `{"count": 131, "symptoms": ["itching", "skin_rash", ...]}` — the
exact vocabulary the extractor and model use.

### `POST /api/predict`

Request:

```json
{ "text": "I have itching and a skin rash, but no fever." }
```

Response (HTTP 200, actual output):

```json
{
  "input_text": "I have itching and a skin rash, but no fever.",
  "recognised_symptoms": ["itching", "skin_rash"],
  "negated_symptoms": ["high_fever"],
  "matched_phrases": {
    "itching": "itching",
    "skin_rash": "skin rash",
    "high_fever": "fever"
  },
  "predictions": [
    { "condition": "Fungal infection", "model_score": 0.263 },
    { "condition": "Drug Reaction", "model_score": 0.143 },
    { "condition": "Acne", "model_score": 0.068 }
  ],
  "score_note": "Model scores rank conditions within this prototype; they are not clinical probabilities or risk estimates.",
  "disclaimer": "Research prototype only — ..."
}
```

If no symptoms are recognised (including negated-only text such as
"No fever and no cough."), the response is **HTTP 422** with `error`,
empty `recognised_symptoms`, any `negated_symptoms`, and no prediction.
Empty, non-string, or over-5,000-character `text` also returns 422.

### `POST /api/transcribe`

Multipart form upload with field name `audio` (max 10 MB by default).
Audio is converted with ffmpeg in a temporary directory, transcribed via
Google's speech service, and deleted after use. Success returns
`{transcript, privacy_note, disclaimer}`; missing/empty files return 400,
and transcription failures return 422 with a plain-language error.

## Run locally

Requirements: Python 3.10–3.12 recommended (SpeechRecognition currently
emits deprecation warnings on 3.12 and may need updates for 3.13+).
`ffmpeg` is optional and only needed for voice transcription; typed text
works without it.

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>. If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open <http://127.0.0.1:5000>.

### Optional ffmpeg (voice input only)

Install ffmpeg and ensure it is on `PATH`, or set `FFMPEG_PATH` to the
executable (see `.env.example`). Without ffmpeg, the transcribe endpoint
returns a clear error and typing still works.

### Docker (optional)

```bash
docker build -t clinical-speech .
docker run --rm -p 5000:5000 clinical-speech
```

The image installs ffmpeg, so voice transcription works in the container
(it still sends audio to Google's speech service).

### Configuration

Configuration is environment-based; see `.env.example`. The app does not
load a `.env` file itself — set variables in your shell or deployment
environment. Never commit a real `.env`.

| Variable | Default | Meaning |
|---|---|---|
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `5000` | Port |
| `FLASK_DEBUG` | `false` | Flask debug mode (keep off outside local dev) |
| `MODEL_NAME` | `logistic_regression` | One of the candidate model names |
| `DATA_DIR` | `data/` | Folder containing `training.csv` |
| `FFMPEG_PATH` | *(PATH lookup)* | Explicit ffmpeg executable |
| `MAX_UPLOAD_BYTES` | `10485760` | Audio upload size limit |

## Tests and verification

```bash
pip install -r requirements-dev.txt
pytest -q                    # 17 tests
python scripts/verify.py     # dataset + extraction + model checks
python scripts/evaluate.py   # grouped evaluation -> reports/evaluation.json
```

Tests cover data cleaning (including misspelling corrections),
synonym/negation extraction, no-symptom handling, model top-k behaviour,
Flask API responses and error cases, grouped evaluation, and transcription
success/failure/timeout with mocks. They need no network, microphone, or
real audio.

## Privacy and security

- No database, no accounts, no name/email or personal-detail collection.
- Typed text is processed by the local Flask app and not stored.
- Optional audio is sent to Google's speech service for transcription; the
  UI states this before recording/upload. Audio files are temporary and
  deleted after transcription, including on failure.
- Configuration is environment-based; debug mode is off by default; no
  credentials are hardcoded anywhere in this repository.
- `.gitignore`/`.dockerignore` exclude recordings, transcripts, `.env`,
  caches, and bytecode.
- Keep recordings, transcripts, and local configuration out of version
  control; `.gitignore` already excludes them.

## Limitations

- The dataset is tiny, duplicated, near-duplicated, and synthetic-looking;
  grouped-CV scores measure prototype-variant recognition, not clinical
  accuracy. There is no external or prospective validation.
- Symptom extraction is rule-based English phrase matching: no spelling
  correction, uncertainty, severity, duration, or clinical context, and
  negation scope is a simple window that complex sentences can defeat.
- "Fever" maps to the dataset's `high_fever` feature; the dataset's
  symptom/condition vocabulary is fixed and historically quirky.
- Transcription depends on ffmpeg, network access, and Google's speech
  service; accuracy varies with accent, noise, and language. Only typed
  text is fully local.
- This prototype must not be used for real diagnosis, triage, or treatment
  decisions.

## Future work

- Replace the duplicated toy dataset with a properly governed clinical
  dataset and external validation.
- Evaluate symptom extraction against clinician-annotated transcripts,
  including negation, uncertainty, and lay language.
- Add calibration analysis on genuinely independent data.
- Compare rule-based extraction with clinical NLP models without
  overstating either.
- Add accessibility and multilingual speech evaluation.
- Conduct clinical safety review before any real-world use.

## Authors

Milind Pruthi — [GitHub](https://github.com/MilindPruthi09) ·
[LinkedIn](https://www.linkedin.com/in/milind-pruthi-5a0944216/)

Original prototype credited to Milind Pruthi and Chinmaya Purohit. This
clean rebuild retains that credit; no contribution split is claimed.
