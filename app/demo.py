import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

PROJECT = Path(__file__).resolve().parents[1]

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER = PROJECT / "models/task1/best_adapter"

SYSTEM_PROMPT = """
You are a biomedical abbreviation resolution assistant.
Identify the expansion of the specified abbreviation using
only the provided biomedical context.
Return only the expansion.
Do not provide explanations or additional medical information.
"""

def load_model():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        device_map={"": "cpu"}
    )

    model = PeftModel.from_pretrained(base, str(ADAPTER))
    model.eval()

    return tokenizer, model

def resolve_abbreviation(tokenizer, model, context, abbreviation):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context: {context}\n"
                f"Abbreviation: {abbreviation}\n"
                "Expansion:"
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = output[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated,
        skip_special_tokens=True
    ).strip()


if __name__ == "__main__":
    print("Healthcare-SLM: Offline Abbreviation Assistant")
    print("Loading model...")

    tokenizer, model = load_model()

    print("Model loaded successfully.")

    while True:
        context = input("\nEnter biomedical context (or 'exit'): ")

        if context.lower() == "exit":
            break

        abbreviation = input("Enter abbreviation: ")

        result = resolve_abbreviation(
            tokenizer, model, context, abbreviation
        )

        print("\nPossible expansion:", result)
        print("WARNING: Experimental output. Clinician review required.")