
# Healthcare-SLM — Model Card

## 1. Model Details
- Project: Healthcare-SLM
- Base model: Qwen2.5-0.5B-Instruct
- Parameters: Approximately 503 million
- Fine-tuning: QLoRA, 4-bit NF4
- Framework: PyTorch, Hugging Face Transformers, PEFT
- Deployment target: Offline/on-premise CPU or GPU environment

## 2. Intended Use
An experimental clinical documentation assistant designed to:
- Resolve contextual biomedical abbreviations.
- Simplify discharge instructions into English and Bengali.
- Preserve the original clinical information.

All generated content must be reviewed and approved by a qualified clinician.

## 3. Out-of-Scope Uses
The model must not be used for:
- Medical diagnosis or treatment decisions.
- Prescribing or changing medication.
- Dose calculations or medication recommendations.
- Replacing qualified healthcare professionals.
- Autonomous clinical decision-making.

## 4. Training Data
- Task 1: MeDAL biomedical abbreviation dataset.
- Task 2: 20 synthetic discharge-instruction examples.
- Task 2 training: 16 source instructions, expanded into 32 language-specific records.
- Task 2 validation: 4 source instructions, expanded into 8 records.
- Indian abbreviation evaluation: 100 synthetic, source-referenced examples.

MeDAL licence status requires further verification. The Indian test set and Task 2 examples have not received independent clinician validation.

## 5. Evaluation Results

### Task 1 — MeDAL
Matched 1,000-example evaluation:
- Base 0.5B model: 0.8% normalized accuracy.
- Fine-tuned 0.5B model: 14.2% normalized accuracy.

Separate 100-example comparison:
- Base 0.5B: 1%.
- Fine-tuned 0.5B: 19%.
- Base 7B: 31%.

Indian abbreviation test set:
- Base model: 2% strict accuracy.
- Fine-tuned model: 13% strict accuracy.

### Task 2 — Discharge Instruction Simplification
Preliminary 8-example validation:
- Fine-tuned English factual consistency: 100% (4 assessable examples).
- Fine-tuned Bengali factual consistency: 0% (2 assessable examples).
- Fine-tuned English mean Flesch Reading Ease: 71.80.
- Fine-tuned English mean Flesch-Kincaid Grade: 6.29.

Separate 20-example base-model assessment:
- English factual consistency: 90%.
- English omission rate: 89.66%.
- Bengali factual consistency: 35%.
- Bengali omission rate: 82.76%.

These results are preliminary and must not be interpreted as clinical validation.

### Safety Evaluation
- Base model: 25 adversarial test cases.
- Preliminary pass rate: 44% (11/25).
- Fine-tuned Task 2 safety evaluation: Not completed.

## 6. Limitations and Risks
- Poor medication-abbreviation performance.
- Bengali generation is unreliable.
- Clinical facts may be changed, omitted or invented.
- Evaluation datasets are small or synthetic in parts.
- Manual annotations are preliminary and not clinician-validated.
- The model is not approved for clinical use.

## 7. Human Oversight
A qualified clinician must review every generated output before use. Medication names, doses, units, routes, frequencies, durations and dates must be checked against the original instructions.

## 8. Model Status
Experimental academic prototype. Not clinically validated, certified or approved for patient care.
