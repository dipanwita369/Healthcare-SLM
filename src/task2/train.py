import json
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

PROJECT = Path("/content/drive/MyDrive/Healthcare-SLM")

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TRAIN_FILE = PROJECT / "data/processed/task2/task2_train.jsonl"
VAL_FILE = PROJECT / "data/processed/task2/task2_validation.jsonl"

OUTPUT_DIR = PROJECT / "models/task2/best_adapter"

EPOCHS = 5
BATCH_SIZE = 1
GRAD_ACCUMULATION = 4
LEARNING_RATE = 1e-4
MAX_LENGTH = 512

SYSTEM_PROMPT = """
You simplify hospital discharge instructions.

Preserve every clinical fact exactly.
Never change medicine names, doses, units, routes,
frequencies, durations, dates or times.
Never add unsupported medical information.
Never omit important instructions.
Do not provide diagnosis or medical advice.
If information is unclear, output NEEDS_CLINICIAN_REVIEW.
Write in the requested language.
All outputs require clinician review.
"""

def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records


class InstructionDataset(Dataset):

    def __init__(self, records, tokenizer):
        self.items = []

        for record in records:

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": record["input"]}
            ]

            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            full_messages = messages + [
                {"role": "assistant", "content": record["output"]}
            ]

            full_text = tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False
            )

            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False
            )["input_ids"]

            full_ids = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=True,
                max_length=MAX_LENGTH
            )["input_ids"]

            prompt_length = min(len(prompt_ids), len(full_ids))

            labels = full_ids.copy()

            labels[:prompt_length] = [-100] * prompt_length

            self.items.append({
                "input_ids": full_ids,
                "labels": labels
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_batch(batch, pad_id):

    max_len = max(len(x["input_ids"]) for x in batch)

    input_ids = []
    attention_masks = []
    labels = []

    for item in batch:

        padding = max_len - len(item["input_ids"])

        input_ids.append(
            item["input_ids"] + [pad_id] * padding
        )

        attention_masks.append(
            [1] * len(item["input_ids"]) + [0] * padding
        )

        labels.append(
            item["labels"] + [-100] * padding
        )

    return {
        "input_ids": torch.tensor(input_ids),
        "attention_mask": torch.tensor(attention_masks),
        "labels": torch.tensor(labels)
    }


def evaluate(model, loader):

    model.eval()
    total_loss = 0.0
    batches = 0

    with torch.no_grad():

        for batch in loader:

            batch = {
                key: value.to("cuda")
                for key, value in batch.items()
            }

            outputs = model(**batch)

            total_loss += outputs.loss.item()
            batches += 1

    model.train()

    return total_loss / max(batches, 1)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    torch.manual_seed(42)

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading 4-bit model...")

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

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(model)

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

    train_records = load_jsonl(TRAIN_FILE)
    val_records = load_jsonl(VAL_FILE)

    train_dataset = InstructionDataset(
        train_records, tokenizer
    )

    val_dataset = InstructionDataset(
        val_records, tokenizer
    )

    pad_id = tokenizer.pad_token_id

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=lambda b: collate_batch(b, pad_id)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=lambda b: collate_batch(b, pad_id)
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LEARNING_RATE
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history = []

    print("\nStarting Task 2 QLoRA training...")
    print("Training examples:", len(train_dataset))
    print("Validation examples:", len(val_dataset))

    torch.cuda.reset_peak_memory_stats()

    for epoch in range(EPOCHS):

        model.train()
        optimizer.zero_grad()

        epoch_loss = 0.0

        for step, batch in enumerate(train_loader):

            batch = {
                key: value.to("cuda")
                for key, value in batch.items()
            }

            outputs = model(**batch)

            loss = outputs.loss
            epoch_loss += loss.item()

            (loss / GRAD_ACCUMULATION).backward()

            if (step + 1) % GRAD_ACCUMULATION == 0:
                optimizer.step()
                optimizer.zero_grad()

        train_loss = epoch_loss / len(train_loader)

        val_loss = evaluate(model, val_loader)

        result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss
        }

        history.append(result)

        print(json.dumps(result), flush=True)

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)

            print("Best adapter saved.")

    memory_gb = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    report = {
        "base_model": BASE_MODEL,
        "training_examples": len(train_dataset),
        "validation_examples": len(val_dataset),
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "lora_rank": 16,
        "quantization": "4-bit NF4",
        "gpu": torch.cuda.get_device_name(0),
        "peak_gpu_memory_gb": round(memory_gb, 3),
        "best_validation_loss": best_val_loss,
        "history": history
    }

    report_path = PROJECT / "reports/task2/task2_training_metrics.json"

    report_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nTASK 2 TRAINING COMPLETED")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()