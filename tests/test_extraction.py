from clinical_speech.extraction import SymptomExtractor

SYMPTOMS = ["itching", "skin_rash", "high_fever", "cough", "loss_of_appetite", "breathlessness"]


def test_synonyms_and_negation():
    extractor = SymptomExtractor(SYMPTOMS)
    result = extractor.extract("I am itchy and have a rash, but no fever.")
    assert result.recognised == ["itching", "skin_rash"]
    assert result.negated == ["high_fever"]


def test_no_symptoms_recognised():
    extractor = SymptomExtractor(SYMPTOMS)
    result = extractor.extract("I feel generally unwell today.")
    assert result.recognised == []
    assert result.negated == []


def test_no_appetite_is_positive_loss_of_appetite():
    extractor = SymptomExtractor(SYMPTOMS)
    result = extractor.extract("I have no appetite and I am short of breath.")
    assert result.recognised == ["loss_of_appetite", "breathlessness"]
    assert result.negated == []


def test_contraction_and_postposed_negation():
    extractor = SymptomExtractor(SYMPTOMS)
    result = extractor.extract("I don't have a fever, but I do have a cough.")
    assert result.recognised == ["cough"]
    assert result.negated == ["high_fever"]

    result = extractor.extract("I am fever free but still coughing with cough.")
    assert "high_fever" in result.negated
    assert "cough" in result.recognised


def test_longest_phrase_wins():
    extractor = SymptomExtractor(["pain", "pain_behind_the_eyes", "headache"])
    result = extractor.extract("I have pain behind the eyes and a headache.")
    assert result.recognised == ["pain_behind_the_eyes", "headache"]
