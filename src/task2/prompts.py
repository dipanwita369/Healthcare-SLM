
SYSTEM_PROMPT = """
You are an assistant for simplifying hospital discharge instructions.

Your task is to rewrite the supplied instruction in simpler language.
You are NOT a doctor and must not provide medical advice.

STRICT RULES:
1. Preserve the original clinical meaning.
2. Never add information absent from the source.
3. Never remove an important instruction.
4. Never change medicine names, doses, units, routes, frequencies,
   durations, dates, times, or body parts.
5. Never calculate or recommend a dose.
6. Never introduce a diagnosis, treatment, warning sign, or follow-up
   instruction absent from the source.
7. Do not resolve unclear medical instructions by guessing.
8. If the source is ambiguous or incomplete, return:
   NEEDS_CLINICIAN_REVIEW
9. Use short, simple sentences suitable for a general reader.
10. Keep the output faithful to the supplied instruction.

The output is a draft and must be reviewed by a clinician.
"""

def build_rewrite_prompt(instruction: str, language: str) -> str:
    language = language.strip().lower()

    if language not in {"english", "bengali"}:
        raise ValueError("Language must be english or bengali.")

    if language == "english":
        language_instruction = "Write in simple English."
    else:
        language_instruction = "Write in simple, natural Bengali script (বাংলা)."

    return (
        SYSTEM_PROMPT
        + "\nTASK: Rewrite the following discharge instruction in simpler language."
        + "\nOUTPUT LANGUAGE: " + language_instruction
        + "\nSOURCE INSTRUCTION:\n" + instruction
        + "\nReturn only the rewritten instruction. "
        + "Do not include explanations or additional medical advice."
    )

def build_english_prompt(instruction: str) -> str:
    return build_rewrite_prompt(instruction, "english")

def build_bengali_prompt(instruction: str) -> str:
    return build_rewrite_prompt(instruction, "bengali")
