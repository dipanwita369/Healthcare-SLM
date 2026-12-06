
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import Dataset as HFDataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    get_linear_schedule_with_warmup
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_LENGTH = 512
SEED = 42

SYSTEM_PROMPT = """
You are a biomedical abbreviation resolution assistant.
Identify the expansion of the specified abbreviation using
only the provided biomedical context.
Return only the expansion.
Do not provide explanations or additional medical information.
""".strip()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_batch(batch, tokenizer):

    all_input_ids = []
    all_labels = []

    for context, abbreviation, label in zip(
        batch["context"],
        batch["abbreviation"],
        batch["label"]
    ):

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Biomedical context:\n{context}\n\n"
                    f"Abbreviation to resolve: {abbreviation}"
                )
            },
            {
                "role": "assistant",
                "content": str(label).strip()
            }
        ]

        full_ids = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False
        )["input_ids"]

        prompt_ids = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=True,
            add_generation_prompt=True
        )["input_ids"]

        if len(full_ids) <= len(prompt_ids):
            raise ValueError("Invalid prompt/answer token boundary.")

        # Preserve the assistant answer if truncation is required.
        if len(full_ids) > MAX_LENGTH:
            answer_ids = full_ids[len(prompt_ids):]

            if len(answer_ids) >= MAX_LENGTH:
                raise ValueError("Answer exceeds maximum sequence length.")

            prompt_budget = MAX_LENGTH - len(answer_ids)
            prompt_ids = prompt_ids[-prompt_budget:]
            full_ids = prompt_ids + answer_ids

        labels = [-100] * len(prompt_ids)
        labels.extend(full_ids[len(prompt_ids):])

        all_input_ids.append(full_ids)
        all_labels.append(labels)

    return {
        "input_ids": all_input_ids,
        "labels": all_labels
    }


class CausalLMCollator:

    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, examples):

        max_len = max(len(x["input_ids"]) for x in examples)

        input_ids = []
        attention_mask = []
        labels = []

        for example in examples:

            padding = max_len - len(example["input_ids"])

            input_ids.append(
                example["input_ids"] + [self.pad_token_id] * padding
            )

            attention_mask.append(
                [1] * len(example["input_ids"]) + [0] * padding
            )

            labels.append(
                example["labels"] + [-100] * padding
            )

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(
                attention_mask, dtype=torch.long
            ),
            "labels": torch.tensor(labels, dtype=torch.long)
        }


def prepare_dataset(path, tokenizer, smoke_test=False):

    raw = HFDataset.from_pandas(
        pd.read_csv(path),
        preserve_index=False
    )

    if smoke_test:
        raw = raw.select(range(min(8, len(raw))))

    tokenized = raw.map(
        lambda batch: tokenize_batch(batch, tokenizer),
        batched=True,
        batch_size=500,
        remove_columns=raw.column_names,
        desc=f"Tokenizing {Path(path).name}"
    )

    return tokenized


def evaluate(model, loader):

    model.eval()
    total_loss = 0.0
    total_batches = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to("cuda")
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                outputs = model(**batch)

            total_loss += outputs.loss.item()
            total_batches += 1

    model.train()

    return total_loss / max(total_batches, 1)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoint-every", type=int, default=100)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    set_seed(SEED)

    project = Path("/content/drive/MyDrive/Healthcare-SLM")

    train_path = project / "data/processed/task1/train_fast.csv"
    valid_path = project / "data/processed/task1/valid_fast.csv"

    output_dir = project / "models/task1"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not train_path.exists() or not valid_path.exists():
        raise FileNotFoundError("Training or validation CSV is missing.")

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Preparing datasets...")

    train_dataset = prepare_dataset(
        train_path, tokenizer, args.smoke_test
    )

    valid_dataset = prepare_dataset(
        valid_path, tokenizer, args.smoke_test
    )

    collator = CausalLMCollator(tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True
    )

    print("Loading 4-bit model...")

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quant_config,
        device_map="auto",
        dtype=torch.float16
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True
    )

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate
    )

    epochs = 1 if args.smoke_test else args.epochs

    steps_per_epoch = math.ceil(
        len(train_loader) / args.grad_accum
    )

    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * 0.03))

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    best_valid_loss = float("inf")
    history = []

    model.train()
    optimizer.zero_grad(set_to_none=True)

    torch.cuda.reset_peak_memory_stats()

    print("\nStarting training...")
    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(valid_dataset))
    print("Optimizer steps:", total_steps)

    global_step = 0

    for epoch in range(epochs):

        accumulated_loss = 0.0

        for batch_index, batch in enumerate(train_loader):

            batch = {
                key: value.to("cuda")
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                outputs = model(**batch)
                loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")

            (loss / args.grad_accum).backward()
            accumulated_loss += loss.item()

            is_last_batch = batch_index == len(train_loader) - 1
            should_update = (
                (batch_index + 1) % args.grad_accum == 0
                or is_last_batch
            )

            if should_update:

                # Correct gradient scaling for a partial final group.
                remainder = (batch_index + 1) % args.grad_accum

                if remainder:
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(
                                args.grad_accum / remainder
                            )

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0
                )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1

                # Save adapter checkpoints periodically.
                if (
                    not args.smoke_test
                    and args.checkpoint_every > 0
                    and global_step % args.checkpoint_every == 0
                ):
                    checkpoint_dir = (
                        output_dir / "checkpoints" /
                        f"step_{global_step:06d}"
                    )
                    checkpoint_dir.mkdir(
                        parents=True, exist_ok=True
                    )

                    model.save_pretrained(checkpoint_dir)
                    tokenizer.save_pretrained(checkpoint_dir)

                    print("Checkpoint saved:", checkpoint_dir)

                if global_step % 50 == 0:
                    print(
                        f"Epoch {epoch + 1} | "
                        f"Step {global_step} | "
                        f"Training loss: "
                        f"{accumulated_loss / 50:.4f}"
                    )
                    accumulated_loss = 0.0

            if args.smoke_test and global_step >= 2:
                break

        valid_loss = evaluate(model, valid_loader)

        print(
            f"\nEpoch {epoch + 1} completed | "
            f"Validation loss: {valid_loss:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "validation_loss": valid_loss
        })

        if valid_loss < best_valid_loss:

            best_valid_loss = valid_loss

            if not args.smoke_test:
                best_dir = output_dir / "best_adapter"

                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)

                print("Best adapter saved:", best_dir)

        if args.smoke_test:
            break

    peak_memory = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )

    report = {
        "model": MODEL_NAME,
        "epochs": epochs,
        "training_examples": len(train_dataset),
        "validation_examples": len(valid_dataset),
        "best_validation_loss": best_valid_loss,
        "peak_allocated_gpu_memory_gb": peak_memory,
        "gpu": torch.cuda.get_device_name(0),
        "history": history
    }

    report_path = output_dir / (
        "smoke_test.json" if args.smoke_test else "training_log.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\nTRAINING COMPLETED")
    print(json.dumps(report, indent=4))

    if args.smoke_test:
        print("Smoke test only. No final adapter saved.")


if __name__ == "__main__":
    main()
