"""Transparent rule-based symptom extraction.

This is intentionally not a clinical NLP model.  It matches the dataset's
symptom vocabulary, plus a small reviewed set of lay synonyms, using longest
phrase matching.  Negated mentions are reported separately and are not sent
to the classifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Lay phrases mapped to dataset feature names.  Entries are ignored when the
# feature is not present in the loaded dataset vocabulary.
SYNONYMS: dict[str, str] = {
    "itchy": "itching",
    "itchiness": "itching",
    "rash": "skin_rash",
    "skin eruptions": "nodal_skin_eruptions",
    "sneezing repeatedly": "continuous_sneezing",
    "sneezing a lot": "continuous_sneezing",
    "joint ache": "joint_pain",
    "aching joints": "joint_pain",
    "tummy pain": "abdominal_pain",
    "belly pain": "abdominal_pain",
    "stomach ache": "stomach_pain",
    "heartburn": "acidity",
    "mouth ulcers": "ulcers_on_tongue",
    "throwing up": "vomiting",
    "puking": "vomiting",
    "painful urination": "burning_micturition",
    "burning when urinating": "burning_micturition",
    "burning pee": "burning_micturition",
    "frequent urination": "polyuria",
    "urinating frequently": "polyuria",
    "tired": "fatigue",
    "exhausted": "fatigue",
    "tiredness": "fatigue",
    "gained weight": "weight_gain",
    "put on weight": "weight_gain",
    "lost weight": "weight_loss",
    "losing weight": "weight_loss",
    "anxious": "anxiety",
    "cold hands": "cold_hands_and_feet",
    "cold feet": "cold_hands_and_feet",
    "fever": "high_fever",
    "temperature": "high_fever",
    "short of breath": "breathlessness",
    "shortness of breath": "breathlessness",
    "difficulty breathing": "breathlessness",
    "breathing difficulty": "breathlessness",
    "sweaty": "sweating",
    "head ache": "headache",
    "yellow skin": "yellowish_skin",
    "yellow eyes": "yellowing_of_eyes",
    "dark pee": "dark_urine",
    "lost appetite": "loss_of_appetite",
    "no appetite": "loss_of_appetite",
    "poor appetite": "loss_of_appetite",
    "pain behind eyes": "pain_behind_the_eyes",
    "back ache": "back_pain",
    "diarrhea": "diarrhoea",
    "loose stools": "diarrhoea",
    "loose motions": "diarrhoea",
    "blocked nose": "congestion",
    "stuffy nose": "congestion",
    "runny nose": "runny_nose",
    "sore throat": "throat_irritation",
    "throat pain": "throat_irritation",
    "swollen glands": "swollen_lymph_nodes",
    "swollen lymph glands": "swollen_lymph_nodes",
    "stomach swelling": "swelling_of_stomach",
    "bloated stomach": "swelling_of_stomach",
    "blurred vision": "blurred_and_distorted_vision",
    "distorted vision": "blurred_and_distorted_vision",
    "neck pain": "neck_pain",
    "dizzy": "dizziness",
    "feeling dizzy": "dizziness",
    "spinning sensation": "spinning_movements",
    "unsteady": "loss_of_balance",
    "muscle ache": "muscle_pain",
    "muscle aches": "muscle_pain",
    "body ache": "muscle_pain",
    "body aches": "muscle_pain",
    "chest ache": "chest_pain",
    "fast heartbeat": "fast_heart_rate",
    "rapid heartbeat": "fast_heart_rate",
    "heart palpitations": "palpitations",
    "swollen legs": "swollen_legs",
    "swollen feet": "swollen_legs",
    "painful walking": "painful_walking",
    "knee ache": "knee_pain",
    "hip ache": "hip_joint_pain",
    "stiff neck": "stiff_neck",
    "red eyes": "redness_of_eyes",
    "watery eyes": "watering_from_eyes",
    "sinus pressure": "sinus_pressure",
    "runny eyes": "watering_from_eyes",
    "loss of smell": "loss_of_smell",
    "cannot smell": "loss_of_smell",
    "can't smell": "loss_of_smell",
    "loss of taste": "loss_of_taste",
    "cannot taste": "loss_of_taste",
    "can't taste": "loss_of_taste",
    "feverish": "high_fever",
    "high temperature": "high_fever",
    "nauseous": "nausea",
    "vomited": "vomiting",
    "sore joints": "joint_pain",
    "dyschromic patches": "dyschromic_patches",
    "discoloured patches": "dyschromic_patches",
    "discolored patches": "dyschromic_patches",
    "toxic look": "toxic_look_typhos",
    "swollen extremities": "swollen_extremities",
    "cold hands and feet": "cold_hands_and_feet",
    "abdominal distension": "distension_of_abdomen",
    "bloated abdomen": "distension_of_abdomen",
}

_NEGATION_CUES = {
    "no",
    "not",
    "never",
    "without",
    "denies",
    "denied",
    "deny",
    "absent",
    "none",
    "free",
    "negative",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "haven't",
    "hasn't",
    "cannot",
}
_CLAUSE_SPLIT = re.compile(r"[.;!?,\n]+|\bbut\b|\bhowever\b", re.IGNORECASE)


def normalise_text(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _feature_phrases(feature: str) -> set[str]:
    phrase = feature.replace("_", " ").strip()
    phrases = {phrase}
    # A few source spellings are easier to recognise in corrected form.
    corrections = {
        "toxic look typhos": "toxic look",
        "dyschromic patches": "discoloured patches",
    }
    if phrase in corrections:
        phrases.add(corrections[phrase])
    return phrases


@dataclass(frozen=True)
class ExtractionResult:
    recognised: list[str]
    negated: list[str]
    matched_phrases: dict[str, str]


class SymptomExtractor:
    """Longest-phrase symptom matcher over a fixed vocabulary."""

    def __init__(self, symptoms: list[str]):
        self.symptoms = list(symptoms)
        phrase_to_feature: dict[str, str] = {}
        for feature in self.symptoms:
            for phrase in _feature_phrases(feature):
                phrase_to_feature[normalise_text(phrase)] = feature
        for phrase, feature in SYNONYMS.items():
            if feature in self.symptoms:
                phrase_to_feature[normalise_text(phrase)] = feature
        # Longest first so e.g. "pain behind the eyes" wins over shorter
        # overlapping phrases.
        self._phrases = sorted(
            phrase_to_feature.items(), key=lambda item: (-len(item[0]), item[0])
        )

    def extract(self, text: str) -> ExtractionResult:
        if not text or not text.strip():
            return ExtractionResult([], [], {})

        positive: dict[str, str] = {}
        negated: dict[str, str] = {}

        for clause in _CLAUSE_SPLIT.split(text):
            normalised = normalise_text(clause)
            if not normalised:
                continue
            occupied = [False] * len(normalised)
            for phrase, feature in self._phrases:
                pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
                for match in pattern.finditer(normalised):
                    start, end = match.span()
                    if any(occupied[start:end]):
                        continue
                    for index in range(start, end):
                        occupied[index] = True
                    before = normalised[:start].strip().split()
                    window = before[-4:]
                    after = normalised[end:].strip().split()[:2]
                    is_negated = any(
                        token in _NEGATION_CUES for token in window
                    ) or any(token in {"free", "absent"} for token in after)
                    # "no appetite" is itself a positive synonym for
                    # loss_of_appetite; the cue is inside the matched phrase,
                    # not in `before`, so it is not negated here.
                    if is_negated:
                        negated.setdefault(feature, phrase)
                    else:
                        positive.setdefault(feature, phrase)

        recognised = [s for s in self.symptoms if s in positive]
        negated_only = [
            s for s in self.symptoms if s in negated and s not in positive
        ]
        matched = {s: positive[s] for s in recognised}
        matched.update({s: negated[s] for s in negated_only})
        return ExtractionResult(recognised, negated_only, matched)
