
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from task2.prompts import (
    build_english_prompt,
    build_bengali_prompt
)

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. GPU is required.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        device_map="auto"
    )

    model.eval()

    return tokenizer, model


def generate_rewrite(tokenizer, model, instruction, language):

    if language == "english":
        prompt = build_english_prompt(instruction)
    elif language == "bengali":
        prompt = build_bengali_prompt(instruction)
    else:
        raise ValueError("Unsupported language.")

    messages = [
        {
            "role": "system",
            "content": "Follow the supplied instructions exactly."
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    # Format chat as text first
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Tokenize separately to obtain a proper BatchEncoding
    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt"
    )

    inputs = inputs.to(model.device)

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[-1]

    generated_tokens = output[0][input_length:]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    return result if result else "NEEDS_CLINICIAN_REVIEW"


def run(input_path, output_path):

    source = pd.read_csv(input_path)
    evaluation = pd.read_csv(output_path)

    if len(source) != len(evaluation):
        raise ValueError("Source and evaluation row counts do not match.")

    if source["id"].tolist() != evaluation["id"].tolist():
        raise ValueError("Source and evaluation IDs do not match.")

    tokenizer, model = load_model()

    torch.cuda.reset_peak_memory_stats()

    start_time = time.time()

    english_outputs = []
    bengali_outputs = []

    for index, row in source.iterrows():

        instruction = str(row["source_instruction"])

        english = generate_rewrite(
            tokenizer, model, instruction, "english"
        )

        bengali = generate_rewrite(
            tokenizer, model, instruction, "bengali"
        )

        english_outputs.append(english)
        bengali_outputs.append(bengali)

        print(f"Completed {index + 1}/{len(source)}", flush=True)

    evaluation["base_english_output"] = english_outputs
    evaluation["base_bengali_output"] = bengali_outputs

    evaluation.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    elapsed = time.time() - start_time

    metrics = {
        "model": BASE_MODEL,
        "examples": len(source),
        "languages_per_example": 2,
        "total_generated_outputs": len(source) * 2,
        "generation_time_seconds": round(elapsed, 2),
        "peak_allocated_gpu_gb": round(
            torch.cuda.max_memory_allocated() / 1024**3, 3
        ),
        "peak_reserved_gpu_gb": round(
            torch.cuda.max_memory_reserved() / 1024**3, 3
        ),
        "gpu": torch.cuda.get_device_name(0)
    }

    report_path = Path(output_path).with_name(
        "task2_inference_metrics.json"
    )

    report_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8"
    )

    print("\nTask 2 inference completed.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    run(args.input, args.output)
