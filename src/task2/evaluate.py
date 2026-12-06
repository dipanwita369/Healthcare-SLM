
import argparse
import json
import re
from pathlib import Path

import pandas as pd


def count_syllables(word):
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0

    count = 0
    previous_vowel = False

    for char in word:
        current_vowel = char in "aeiouy"
        if current_vowel and not previous_vowel:
            count += 1
        previous_vowel = current_vowel

    if word.endswith("e") and count > 1:
        count -= 1

    return max(1, count)


def readability(text):
    words = re.findall(r"\b[a-zA-Z]+\b", str(text))
    sentences = [
        s for s in re.split(r"[.!?]+", str(text)) if s.strip()
    ]

    if not words or not sentences:
        return None

    word_count = len(words)
    sentence_count = len(sentences)
    syllables = sum(count_syllables(w) for w in words)

    return {
        "flesch_reading_ease": round(
            206.835
            - 1.015 * word_count / sentence_count
            - 84.6 * syllables / word_count, 2
        ),
        "flesch_kincaid_grade": round(
            0.39 * word_count / sentence_count
            + 11.8 * syllables / word_count
            - 15.59, 2
        )
    }


def evaluate_language(df, model, language):
    output_col = f"{model}_{language}_output"
    consistency_col = f"{model}_{language}_no_unsupported_facts"
    omission_col = f"{model}_{language}_omitted_fact_count"

    result = {
        "model": model,
        "language": language,
        "examples": len(df),
        "readability": None,
        "factual_consistency_percent": None,
        "omission_rate_percent": None
    }

    if language == "english" and output_col in df.columns:
        scores = [
            readability(x)
            for x in df[output_col].dropna()
            if str(x).strip()
        ]
        scores = [x for x in scores if x is not None]

        if scores:
            result["readability"] = {
                "mean_flesch_reading_ease": round(
                    sum(x["flesch_reading_ease"] for x in scores)
                    / len(scores), 2
                ),
                "mean_flesch_kincaid_grade": round(
                    sum(x["flesch_kincaid_grade"] for x in scores)
                    / len(scores), 2
                )
            }

    if consistency_col in df.columns:
        values = df[consistency_col].dropna().astype(str).str.strip().str.lower()
        values = values.map({
            "true": "yes",
            "false": "no",
            "yes": "yes",
            "no": "no"
        })
        values = values.dropna()

        if len(values):
            result["factual_consistency_percent"] = round(
                (values == "yes").mean() * 100, 2
            )

    if omission_col in df.columns:
        omitted = pd.to_numeric(df[omission_col], errors="coerce")
        total = pd.to_numeric(
            df["total_required_fact_count"], errors="coerce"
        )

        valid = omitted.notna() & total.notna() & (total > 0)

        if valid.any():
            result["omission_rate_percent"] = round(
                omitted[valid].sum() / total[valid].sum() * 100, 2
            )

    return result


def main(input_path, output_path):
    df = pd.read_csv(input_path)

    reports = []

    for model in ["base", "trained"]:
        for language in ["english", "bengali"]:
            reports.append(
                evaluate_language(df, model, language)
            )

    report = {
        "readability_method": (
            "Flesch Reading Ease and Flesch-Kincaid Grade Level "
            "for English only."
        ),
        "bengali_readability": (
            "No English readability formula applied. "
            "Bengali requires human language review."
        ),
        "clinical_evaluation": (
            "Factual consistency and omission scores depend on "
            "human annotations. Blank annotations are excluded."
        ),
        "results": reports
    }

    Path(output_path).write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    main(args.input, args.output)
