"""Run leakage-aware grouped evaluation and write reports/evaluation.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR / "src"))

from clinical_speech.data import load_csv  # noqa: E402
from clinical_speech.evaluation import evaluate_models  # noqa: E402


def main() -> int:
    training = load_csv(BASE_DIR / "data" / "training.csv")
    results = evaluate_models(training)
    output = BASE_DIR / "reports" / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(results["method"])
    print(f"Selected model: {results['selected_model']}")
    for name, metrics in sorted(
        results["models"].items(),
        key=lambda item: (-item[1]["macro_f1"], -item[1]["top_3_accuracy"], item[1]["log_loss"]),
    ):
        print(
            f"{name:22} accuracy={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f} "
            f"top3={metrics['top_3_accuracy']:.4f} "
            f"log_loss={metrics['log_loss']:.4f} "
            f"brier={metrics['multiclass_brier']:.4f}"
        )
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
