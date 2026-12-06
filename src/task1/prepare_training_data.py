
import pandas as pd
from pathlib import Path


def extract_context(text, location, window=30):
    """Extract context around the target abbreviation."""

    if not isinstance(text, str):
        return None, None

    words = text.split()

    if location < 0 or location >= len(words):
        return None, None

    abbreviation = words[location]

    start = max(0, location - window)
    end = min(len(words), location + window + 1)

    context_words = words[start:end]

    # Mark the exact target position.
    context_words[location - start] = "[TARGET]"

    context = " ".join(context_words)

    if not abbreviation.strip() or not context.strip():
        return None, None

    return abbreviation, context


def prepare_split(
    input_path,
    output_path,
    sample_fraction,
    random_state=42,
    chunksize=50000
):
    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    if not 0 < sample_fraction <= 1:
        raise ValueError("sample_fraction must be between 0 and 1")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_selected = 0
    invalid_records = 0
    first_chunk = True

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            input_path,
            chunksize=chunksize,
            dtype={
                "ABSTRACT_ID": "string",
                "TEXT": "string",
                "LABEL": "string"
            }
        ),
        start=1
    ):

        # Deterministic sampling within each chunk.
        sampled = chunk.sample(
            frac=sample_fraction,
            random_state=random_state + chunk_number
        )

        records = []

        for row in sampled.itertuples(index=False):

            try:
                location = int(row.LOCATION)

                abbreviation, context = extract_context(
                    row.TEXT,
                    location
                )

                label = str(row.LABEL).strip()

                if (
                    abbreviation is None
                    or context is None
                    or not label
                    or pd.isna(row.ABSTRACT_ID)
                ):
                    invalid_records += 1
                    continue

                records.append({
                    "ABSTRACT_ID": str(row.ABSTRACT_ID),
                    "context": context,
                    "abbreviation": abbreviation,
                    "label": label
                })

            except (ValueError, TypeError, IndexError):
                invalid_records += 1

        if records:
            result = pd.DataFrame(records)

            result.to_csv(
                output_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False
            )

            total_selected += len(result)
            first_chunk = False

        print(
            f"Chunk {chunk_number} processed | "
            f"Examples saved: {total_selected}"
        )

    if first_chunk:
        raise ValueError("No valid examples were generated.")

    print("\nPREPROCESSING COMPLETED")
    print("Output:", output_path)
    print("Valid examples:", total_selected)
    print("Invalid examples:", invalid_records)


if __name__ == "__main__":

    PROJECT = Path(
        "/content/drive/MyDrive/Healthcare-SLM"
    )

    prepare_split(
        PROJECT / "data/processed/medal_grouped/train.csv",
        PROJECT / "data/processed/task1/train_sample.csv",
        sample_fraction=0.025
    )

    prepare_split(
        PROJECT / "data/processed/medal_grouped/valid.csv",
        PROJECT / "data/processed/task1/valid_sample.csv",
        sample_fraction=0.02
    )
