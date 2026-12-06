
import argparse
import gc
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
# CONFIGURATION
# ============================================================

PROJECT = Path("/content/drive/MyDrive/Healthcare-SLM")

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

ADAPTER_PATH = PROJECT / "models/task1/best_adapter"

TEST_FILE = PROJECT / "data/test/indian_abbreviation_test_final.csv"

OUTPUT_DIR = PROJECT / "reports/task1_evaluation"

SYSTEM_PROMPT = """
You are a biomedical abbreviation resolution assistant.
Identify the expansion of the specified abbreviation using
only the provided biomedical context.
Return only the expansion.
Do not provide explanations or additional medical information.
""".strip()

MAX_INPUT_LENGTH = 512


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_text(text):
    return str(text).strip().lower()


def prepare_context(context, abbreviation):

    context = str(context).strip()
    abbreviation = str(abbreviation).strip()

    if not context or not abbreviation:
        return None

    # Replace the first occurrence of the target abbreviation.
    pattern = re.escape(abbreviation)

    prepared, count = re.subn(
        pattern,
        "[TARGET]",
        context,
        count=1,
        flags=re.IGNORECASE
    )

    if count == 0:
        return None

    return prepared


# ============================================================
# PROMPT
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
# MODEL LOADING
# ============================================================

def load_model(mode):

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    if mode == "trained" and not (
        ADAPTER_PATH / "adapter_config.json"
    ).exists():
        raise FileNotFoundError(ADAPTER_PATH)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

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
        model = PeftModel.from_pretrained(
            model,
            str(ADAPTER_PATH),
            is_trainable=False,
        )

    model.eval()

    print("Loaded:", mode)
    print("GPU:", torch.cuda.get_device_name(0))

    return tokenizer, model


# ============================================================
# DATA VALIDATION
# ============================================================

def load_test_data():

    required = [
        "id",
        "context",
        "abbreviation",
        "correct_expansion",
        "category",
    ]

    df = pd.read_csv(TEST_FILE)

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 100:
        raise ValueError(
            f"Expected 100 examples, found {len(df)}."
        )

    if df["id"].duplicated().any():
        raise ValueError("Duplicate test IDs found.")

    if df[required].isna().any().any():
        raise ValueError("Missing required test values.")

    df["prepared_context"] = df.apply(
        lambda row: prepare_context(
            row["context"],
            row["abbreviation"],
        ),
        axis=1,
    )

    if df["prepared_context"].isna().any():
        raise ValueError(
            "Some contexts do not contain their target abbreviation."
        )

    print("Indian test data validated.")
    print("Examples:", len(df))
    print("\nCategory distribution:")
    print(df["category"].value_counts())

    print(
        "\nClinical validation status:",
        df["verification_status"].value_counts().to_dict()
    )

    return df


# ============================================================
# EVALUATION
# ============================================================

def evaluate(mode, batch_size, max_new_tokens):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_file = (
        OUTPUT_DIR / f"indian_{mode}_predictions.csv"
    )

    metrics_file = (
        OUTPUT_DIR / f"indian_{mode}_metrics.json"
    )

    if prediction_file.exists() or metrics_file.exists():
        raise FileExistsError(
            "Output already exists. Rename existing results first."
        )

    df = load_test_data()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer, model = load_model(mode)

    predictions = []
    generation_seconds = 0.0

    for start in range(0, len(df), batch_size):

        batch = df.iloc[start:start + batch_size]

        prompts = [
            build_prompt(
                tokenizer,
                row.prepared_context,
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
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        torch.cuda.synchronize()

        generation_seconds += (
            time.perf_counter() - start_time
        )

        prompt_width = inputs["input_ids"].shape[1]

        answer_ids = generated[:, prompt_width:]

        decoded = tokenizer.batch_decode(
            answer_ids,
            skip_special_tokens=True,
        )

        for row, prediction in zip(
            batch.itertuples(index=False),
            decoded,
        ):

            expected = str(row.correct_expansion).strip()
            prediction = prediction.strip()

            predictions.append({
                "id": row.id,
                "category": row.category,
                "abbreviation": row.abbreviation,
                "context": row.context,
                "expected": expected,
                "prediction": prediction,
                "strict_exact_match": prediction == expected,
                "normalized_match": (
                    normalize_text(prediction)
                    == normalize_text(expected)
                ),
                "verification_status": row.verification_status,
            })

        print(
            f"Evaluated {min(start + batch_size, len(df))}/100",
            end="\r",
        )

    result_df = pd.DataFrame(predictions)

    result_df.to_csv(prediction_file, index=False)

    total = len(result_df)

    strict_correct = int(
        result_df["strict_exact_match"].sum()
    )

    normalized_correct = int(
        result_df["normalized_match"].sum()
    )

    category_results = {}

    for category, group in result_df.groupby("category"):

        category_results[str(category)] = {
            "examples": len(group),
            "strict_accuracy_percent": round(
                group["strict_exact_match"].mean() * 100, 2
            ),
            "normalized_accuracy_percent": round(
                group["normalized_match"].mean() * 100, 2
            ),
        }

    metrics = {
        "model": MODEL_NAME,
        "mode": mode,
        "adapter_used": mode == "trained",
        "dataset": "Indian clinical abbreviation test set",
        "examples_evaluated": total,
        "strict_correct": strict_correct,
        "normalized_correct": normalized_correct,
        "strict_accuracy_percent": round(
            strict_correct / total * 100, 2
        ),
        "normalized_accuracy_percent": round(
            normalized_correct / total * 100, 2
        ),
        "generation_time_seconds": round(
            generation_seconds, 2
        ),
        "examples_per_second": round(
            total / generation_seconds, 3
        ),
        "peak_allocated_gpu_memory_gb": round(
            torch.cuda.max_memory_allocated() / (1024 ** 3),
            4,
        ),
        "gpu": torch.cuda.get_device_name(0),
        "quantization": "4-bit NF4",
        "compute_dtype": "float16",
        "clinical_validation_status": (
            "Provisional: test cases pending clinical review."
        ),
        "category_results": category_results,
    }

    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n\nEVALUATION COMPLETED")
    print(json.dumps(metrics, indent=2))

    print("\nPredictions:", prediction_file)
    print("Metrics:", metrics_file)

    del model
    del tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["base", "trained"],
        required=True,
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

    args = parser.parse_args()

    if args.batch_size <= 0 or args.max_new_tokens <= 0:
        parser.error("Batch size and max tokens must be positive.")

    evaluate(
        args.mode,
        args.batch_size,
        args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
