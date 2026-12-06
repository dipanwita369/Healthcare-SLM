
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

PROJECT = Path("/content/drive/MyDrive/Healthcare-SLM")

TEST_FILE = (
    PROJECT / "data/processed/medal_grouped/test.csv"
)

ADAPTER_PATH = (
    PROJECT / "models/task1/best_adapter"
)

OUTPUT_DIR = (
    PROJECT / "reports/task1_evaluation"
)


# Must remain identical to the training system prompt.
SYSTEM_PROMPT = """
You are a biomedical abbreviation resolution assistant.
Identify the expansion of the specified abbreviation using
only the provided biomedical context.
Return only the expansion.
Do not provide explanations or additional medical information.
""".strip()


# Must remain identical to training preprocessing.
CONTEXT_WINDOW = 30
MAX_INPUT_LENGTH = 512


# ============================================================
# 2. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Match the existing frequency baseline normalization.

    The baseline uses:
        str(text).strip().lower()

    Do not normalize internal whitespace here.
    """

    return str(text).strip().lower()


# ============================================================
# 3. ME DAL PREPROCESSING
# ============================================================

def extract_context(text, location, window=CONTEXT_WINDOW):
    """
    Extract the target abbreviation and surrounding context.

    This function exactly follows the training preprocessing:
    - Split TEXT into words.
    - Extract words[LOCATION].
    - Select a 30-word window on both sides.
    - Replace the target with [TARGET].
    """

    if not isinstance(text, str):
        return None, None

    words = text.split()

    if location < 0 or location >= len(words):
        return None, None

    abbreviation = words[location]

    start = max(0, location - window)
    end = min(len(words), location + window + 1)

    context_words = words[start:end]

    context_words[location - start] = "[TARGET]"

    context = " ".join(context_words)

    if not abbreviation.strip() or not context.strip():
        return None, None

    return abbreviation, context


def prepare_test_batch(data_chunk):
    """
    Convert raw MeDAL records into the same format
    used during training.

    Raw columns:
        ABSTRACT_ID, TEXT, LOCATION, LABEL

    Prepared columns:
        ABSTRACT_ID, context, abbreviation, label
    """

    required_columns = {
        "ABSTRACT_ID",
        "TEXT",
        "LOCATION",
        "LABEL",
    }

    missing = required_columns - set(data_chunk.columns)

    if missing:
        raise ValueError(
            f"Missing required MeDAL columns: {sorted(missing)}"
        )

    records = []
    invalid_records = 0

    for row in data_chunk.itertuples(index=False):

        try:

            if (
                pd.isna(row.ABSTRACT_ID)
                or pd.isna(row.TEXT)
                or pd.isna(row.LOCATION)
                or pd.isna(row.LABEL)
            ):
                invalid_records += 1
                continue

            location = int(row.LOCATION)

            abbreviation, context = extract_context(
                row.TEXT,
                location,
            )

            label = str(row.LABEL).strip()

            if (
                abbreviation is None
                or context is None
                or not label
            ):
                invalid_records += 1
                continue

            records.append({
                "ABSTRACT_ID": str(row.ABSTRACT_ID),
                "context": context,
                "abbreviation": abbreviation,
                "label": label,
            })

        except (ValueError, TypeError, IndexError):
            invalid_records += 1

    prepared = pd.DataFrame(
        records,
        columns=[
            "ABSTRACT_ID",
            "context",
            "abbreviation",
            "label",
        ],
    )

    return prepared, invalid_records


# ============================================================
# 4. PROMPT CONSTRUCTION
# ============================================================

def build_prompt(tokenizer, context, abbreviation):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        },
        {
            "role": "user",
            "content": (
                f"Biomedical context:\n{context}\n\n"
                f"Abbreviation to resolve: {abbreviation}"
            ),
        },
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ============================================================
# 5. MODEL LOADING
# ============================================================

def load_model(mode):

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is unavailable. "
            "Model evaluation requires a GPU. "
            "No model was loaded."
        )

    if mode == "trained" and not (
        ADAPTER_PATH / "adapter_config.json"
    ).exists():

        raise FileNotFoundError(
            f"Trained adapter not found: {ADAPTER_PATH}"
        )

    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    print("Loading 4-bit NF4 base model...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    if mode == "trained":

        print("Loading trained LoRA adapter...")

        model = PeftModel.from_pretrained(
            model,
            str(ADAPTER_PATH),
            is_trainable=False,
        )

    model.eval()

    print("Model loaded successfully.")
    print("GPU:", torch.cuda.get_device_name(0))

    return tokenizer, model


# ============================================================
# 6. CPU-SAFE DATA VALIDATION
# ============================================================

def check_data(limit):

    print("\nChecking raw MeDAL test data...")

    reader = pd.read_csv(
        TEST_FILE,
        chunksize=2000,
        dtype={
            "ABSTRACT_ID": "string",
            "TEXT": "string",
            "LABEL": "string",
        },
    )

    total_raw = 0
    total_valid = 0
    total_invalid = 0

    examples_to_show = []

    for chunk in reader:

        if limit is not None:

            remaining = limit - total_raw

            if remaining <= 0:
                break

            chunk = chunk.iloc[:remaining]

        prepared, invalid = prepare_test_batch(chunk)

        total_raw += len(chunk)
        total_valid += len(prepared)
        total_invalid += invalid

        if len(examples_to_show) < 3 and not prepared.empty:

            examples_to_show.extend(
                prepared.head(
                    3 - len(examples_to_show)
                ).to_dict("records")
            )

        if limit is not None and total_raw >= limit:
            break

    if total_valid == 0:
        raise RuntimeError(
            "No valid test records were found."
        )

    print("\nDATA VALIDATION COMPLETED")
    print("Raw records checked:", total_raw)
    print("Valid records:", total_valid)
    print("Invalid records:", total_invalid)

    print("\nPrepared examples:")

    for example in examples_to_show:
        print(json.dumps(example, indent=2))

    return


# ============================================================
# 7. MODEL EVALUATION
# ============================================================

def evaluate(args):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    suffix = (
        f"_limit{args.limit}"
        if args.limit is not None
        else ""
    )

    prediction_file = OUTPUT_DIR / (
        f"medal_{args.mode}{suffix}_predictions.csv"
    )

    metrics_file = OUTPUT_DIR / (
        f"medal_{args.mode}{suffix}_metrics.json"
    )

    if prediction_file.exists() or metrics_file.exists():

        raise FileExistsError(
            "Evaluation output already exists:\n"
            f"{prediction_file}\n"
            f"{metrics_file}\n"
            "Move or rename previous results before rerunning."
        )

    # Start measuring GPU memory before model loading.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer, model = load_model(args.mode)

    total = 0

    correct_strict = 0
    correct_normalized = 0

    invalid_records = 0

    generation_seconds = 0.0

    first_batch = True

    reader = pd.read_csv(
        TEST_FILE,
        chunksize=2000,
        dtype={
            "ABSTRACT_ID": "string",
            "TEXT": "string",
            "LABEL": "string",
        },
    )

    print("\nStarting evaluation...")
    print("Mode:", args.mode)
    print("Test file:", TEST_FILE)
    print("Limit:", args.limit or "Full test set")
    print("Batch size:", args.batch_size)
    print("Maximum generated tokens:", args.max_new_tokens)

    for raw_chunk in reader:

        prepared, invalid = prepare_test_batch(raw_chunk)

        invalid_records += invalid

        if prepared.empty:
            continue

        # Limit refers to valid examples evaluated.
        if args.limit is not None:

            remaining = args.limit - total

            if remaining <= 0:
                break

            prepared = prepared.iloc[:remaining]

        for start in range(
            0,
            len(prepared),
            args.batch_size,
        ):

            batch = prepared.iloc[
                start:start + args.batch_size
            ]

            prompts = [
                build_prompt(
                    tokenizer,
                    row.context,
                    row.abbreviation,
                )
                for row in batch.itertuples(index=False)
            ]

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_LENGTH,
            )

            inputs = {
                key: value.to("cuda")
                for key, value in inputs.items()
            }

            torch.cuda.synchronize()

            start_time = time.perf_counter()

            with torch.inference_mode():

                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            torch.cuda.synchronize()

            batch_generation_time = (
                time.perf_counter() - start_time
            )

            generation_seconds += batch_generation_time

            prompt_width = inputs["input_ids"].shape[1]

            answer_ids = generated[:, prompt_width:]

            predictions = tokenizer.batch_decode(
                answer_ids,
                skip_special_tokens=True,
            )

            records = []

            for row, prediction in zip(
                batch.itertuples(index=False),
                predictions,
            ):

                expected = str(row.label).strip()
                prediction = prediction.strip()

                # Strict comparison:
                # case, spelling and punctuation must match.
                strict_match = (
                    prediction == expected
                )

                # Comparable with the frequency baseline:
                # lowercase + outer whitespace removal.
                normalized_match = (
                    normalize_text(prediction)
                    == normalize_text(expected)
                )

                correct_strict += int(strict_match)
                correct_normalized += int(normalized_match)

                total += 1

                records.append({
                    "ABSTRACT_ID": row.ABSTRACT_ID,
                    "context": row.context,
                    "abbreviation": row.abbreviation,
                    "expected": expected,
                    "prediction": prediction,
                    "strict_exact_match": strict_match,
                    "normalized_match": normalized_match,
                })

            pd.DataFrame(records).to_csv(
                prediction_file,
                mode="w" if first_batch else "a",
                header=first_batch,
                index=False,
            )

            first_batch = False

            print(
                f"Evaluated: {total} | "
                f"Strict accuracy: "
                f"{correct_strict / total:.4f} | "
                f"Normalized accuracy: "
                f"{correct_normalized / total:.4f}",
                end="\r",
            )

        if args.limit is not None and total >= args.limit:
            break

    if total == 0:
        raise RuntimeError(
            "No valid examples were evaluated."
        )

    strict_accuracy = correct_strict / total

    normalized_accuracy = (
        correct_normalized / total
    )

    peak_memory_gb = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    metrics = {
        "model": MODEL_NAME,
        "mode": args.mode,
        "adapter_used": args.mode == "trained",

        "dataset": "MeDAL grouped test split",
        "test_file": str(TEST_FILE),

        "examples_evaluated": total,
        "invalid_records_encountered": invalid_records,

        "strict_correct_predictions": correct_strict,
        "normalized_correct_predictions": correct_normalized,

        "strict_exact_match_accuracy": strict_accuracy,
        "strict_accuracy_percentage": strict_accuracy * 100,

        "baseline_compatible_accuracy": normalized_accuracy,
        "baseline_compatible_accuracy_percentage": (
            normalized_accuracy * 100
        ),

        "baseline_normalization": (
            "str(text).strip().lower()"
        ),

        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "max_input_length": MAX_INPUT_LENGTH,

        "generation_time_seconds": generation_seconds,

        "examples_per_second": (
            total / generation_seconds
            if generation_seconds > 0
            else None
        ),

        "peak_allocated_gpu_memory_gb": peak_memory_gb,
        "gpu": torch.cuda.get_device_name(0),

        "quantization": "4-bit NF4",
        "compute_dtype": "float16",
    }

    metrics_file.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    print("\n\nEVALUATION COMPLETED")
    print("=" * 60)
    print(json.dumps(metrics, indent=2))

    print("\nPrediction file:", prediction_file)
    print("Metrics file:", metrics_file)


# ============================================================
# 8. COMMAND-LINE ENTRY POINT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the Qwen biomedical abbreviation "
            "resolution model on the grouped MeDAL test set."
        )
    )

    parser.add_argument(
        "--mode",
        choices=["trained", "base"],
        required=True,
        help="Evaluate trained adapter or untrained base model.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of valid examples to evaluate.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--check-data",
        action="store_true",
        help="Validate preprocessing without loading a model.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero.")

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")

    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be greater than zero.")

    if not TEST_FILE.exists():
        raise FileNotFoundError(TEST_FILE)

    if args.check_data:
        check_data(args.limit)
        return

    evaluate(args)


if __name__ == "__main__":
    main()
