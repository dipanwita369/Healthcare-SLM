
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def extract_abbreviation(text, location):
    """Extract the abbreviation at the MeDAL target position."""
    words = str(text).split()
    location = int(location)

    if location < 0 or location >= len(words):
        return None

    return words[location]


def build_frequency_dictionary(
    train_path,
    output_path,
    chunksize=50000
):
    """Build a most-frequent-expansion dictionary using TRAIN only."""

    counts = defaultdict(Counter)
    total_records = 0
    invalid_records = 0

    for chunk in pd.read_csv(
        train_path,
        chunksize=chunksize,
        dtype={"ABSTRACT_ID": "string"}
    ):

        for text, location, label in zip(
            chunk["TEXT"],
            chunk["LOCATION"],
            chunk["LABEL"]
        ):

            if pd.isna(location) or pd.isna(label):
                invalid_records += 1
                continue

            abbreviation = extract_abbreviation(text, location)

            if abbreviation is None:
                invalid_records += 1
                continue

            expansion = str(label).strip().lower()

            if not expansion:
                invalid_records += 1
                continue

            counts[abbreviation][expansion] += 1
            total_records += 1

    mapping = {
        abbreviation: counter.most_common(1)[0][0]
        for abbreviation, counter in counts.items()
    }

    result = {
        "method": "Most frequent expansion per abbreviation",
        "training_records": total_records,
        "invalid_records": invalid_records,
        "unique_abbreviations": len(mapping),
        "mapping": mapping
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    print("Frequency dictionary created.")
    print("Training records:", total_records)
    print("Invalid records:", invalid_records)
    print("Unique abbreviations:", len(mapping))
    print("Saved:", output_path)

    return mapping


def evaluate_frequency_dictionary(
    test_path,
    dictionary_path,
    report_path,
    chunksize=50000
):
    """Evaluate the dictionary against an independent test split."""

    with open(dictionary_path, "r", encoding="utf-8") as file:
        dictionary = json.load(file)["mapping"]

    total = 0
    correct = 0
    covered = 0
    unseen = 0

    for chunk in pd.read_csv(
        test_path,
        chunksize=chunksize,
        dtype={"ABSTRACT_ID": "string"}
    ):

        for text, location, label in zip(
            chunk["TEXT"],
            chunk["LOCATION"],
            chunk["LABEL"]
        ):

            if pd.isna(location) or pd.isna(label):
                continue

            abbreviation = extract_abbreviation(text, location)

            if abbreviation is None:
                continue

            expected = str(label).strip().lower()
            prediction = dictionary.get(abbreviation)

            total += 1

            if prediction is None:
                unseen += 1
                continue

            covered += 1

            if prediction == expected:
                correct += 1

    accuracy = correct / total if total else 0
    coverage = covered / total if total else 0
    covered_accuracy = correct / covered if covered else 0

    report = {
        "baseline": "Most frequent expansion per abbreviation",
        "test_records": total,
        "correct_predictions": correct,
        "unseen_abbreviations": unseen,
        "coverage": coverage,
        "accuracy": accuracy,
        "accuracy_on_covered_examples": covered_accuracy
    }

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nBASELINE EVALUATION")
    print("-------------------")
    print("Test records:", total)
    print("Correct:", correct)
    print("Unseen abbreviations:", unseen)
    print(f"Coverage: {coverage:.4f}")
    print(f"Exact-match accuracy: {accuracy:.4f}")
    print(f"Accuracy on covered examples: {covered_accuracy:.4f}")
    print("Report saved:", report_path)

    return report
