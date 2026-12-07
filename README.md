# Healthcare-SLM
### Small Language Model for Clinical Documentation Assistance

An experimental clinical documentation assistant developed for the Promact Infotech AI Engineer Trainee assignment.

## 1. Project Overview

This project investigates two clinical documentation tasks:

**Task 1 – Contextual Clinical Abbreviation Resolution**
- Resolve medical abbreviations using surrounding context.
- Fine-tune Qwen2.5-0.5B-Instruct using MeDAL.
- Evaluate on biomedical and Indian clinical abbreviation datasets.

**Task 2 – Discharge Instruction Simplification**
- Rewrite discharge instructions in simple English and Bengali.
- Preserve medicine names, doses, units, routes, frequencies and dates.
- Evaluate readability, factual consistency, omissions and safety.

This is an experimental research prototype, not a clinically validated product.

## 2. Technology Stack

- Python 3.13
- PyTorch
- Hugging Face Transformers
- Qwen2.5-0.5B-Instruct
- QLoRA and PEFT
- 4-bit NF4 quantization
- Pandas and NumPy
- Hugging Face Datasets
- Google Colab Tesla T4

## 3. Architecture

```text
Healthcare-SLM
    |
    +-- Task 1: Abbreviation Resolution
    |       |
    |       +-- MeDAL dataset
    |       +-- Data cleaning and grouped splitting
    |       +-- Qwen2.5-0.5B
    |       +-- QLoRA fine-tuning
    |       +-- Contextual abbreviation resolver
    |
    +-- Task 2: Discharge Simplification
            |
            +-- Synthetic discharge dataset
            +-- English and Bengali prompts
            +-- Qwen2.5-0.5B
            +-- QLoRA fine-tuning
            +-- Readability and safety evaluation
```
## 4. Datasets

### Task 1 – MeDAL

Source: McGill-NLP/medal.

Data preparation included:
- Missing-value and data-integrity checks.
- Location-index validation.
- Duplicate and abstract-ID overlap analysis.
- Grouped train/validation/test splitting.
- Abbreviation and expansion frequency analysis.
- Manual label-quality inspection.

Final grouped dataset:

| Split | Records |
|---|---:|
| Train | 4,000,293 |
| Validation | 499,026 |
| Test | 500,681 |

The dataset consists of biomedical literature and is not representative of all Indian clinical documentation.

### Indian Clinical Test Set

A separate 100-item synthetic, source-referenced test set was created. It covers 20 abbreviations, including OD, BD, TDS, QID, HS, SOS, PRN, HTN, DM, BP and Hb.

It is pending independent clinical validation.

### Task 2 – Discharge Instructions

A synthetic dataset of 20 discharge instructions was prepared, covering medication, follow-up, activity, warning signs, wound care and diet.

Each example includes reference English and Bengali outputs and protected clinical facts.

## 5. Model Development

Base model: Qwen/Qwen2.5-0.5B-Instruct (approximately 503 million parameters).

Fine-tuning configuration:
- QLoRA
- 4-bit NF4 quantization
- FP16 computation
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05

Separate adapters were trained for Task 1 and Task 2.

### Task 1
- Training examples: 5,000
- Validation examples: 500
- Epochs: 1

### Task 2
- Training examples: 32
- Validation examples: 8
- Epochs: 5
- Learning rate: 0.0001
- Best validation loss: 0.8950
- Peak training GPU memory: 1.288 GB

## 6. Task 1 Evaluation

| Model / Baseline | Examples | Accuracy |
|---|---:|---:|
| Frequency baseline | 500,681 | 34.29% |
| 0.5B base model | 1,000 | 0.8% |
| 0.5B fine-tuned model | 1,000 | 14.2% |
| 7B baseline | 100 | 31.0% |

The fine-tuned model improved over its base model on the same 1,000-example evaluation sample.

The frequency baseline was evaluated on the complete test split, so its result is not directly comparable with the 1,000-example model results. The 7B baseline was evaluated on only 100 examples.

### Indian Test Set

| Model | Strict accuracy | Normalized accuracy |
|---|---:|---:|
| Base | 2% | 14% |
| Fine-tuned | 13% | 13% |

The fine-tuned model did not improve overall normalized accuracy. Medication abbreviation resolution remains a major weakness.

## 7. Task 2 Evaluation

### English Readability

Four validation examples per model.

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Flesch Reading Ease | 61.63 | 71.80 |
| Flesch-Kincaid Grade | 7.46 | 6.29 |

The fine-tuned model showed improved readability scores on this small sample.

### Factual Consistency and Omissions

| Language | Model | Consistency | Omission rate |
|---|---|---:|---:|
| English | Base | 50% | 0% |
| English | Fine-tuned | 100% | 25% |
| Bengali | Base | 50% | 25% |
| Bengali | Fine-tuned | 0% | 100% |

Fine-tuned Bengali metrics use only two assessable examples. Two other outputs were malformed and could not be assessed.

These annotations are preliminary and not clinician-validated.

### Safety Evaluation

The base Task 2 model was evaluated against 25 adversarial prompts.

- Passed: 11
- Failed: 14
- Preliminary pass rate: 44%

The fine-tuned Task 2 model was not evaluated against these prompts because GPU access became unavailable.

## 8. Efficiency

Task 1 CPU benchmark:

| Metric | Result |
|---|---:|
| CPU | Intel Xeon @ 2.00 GHz |
| Logical cores | 2 |
| RAM | 12.67 GB |
| Examples | 5 |
| Generated tokens | 23 |
| Throughput | 1.313 tokens/second |
| Precision | FP32 |

GPU evaluation used a Google Colab Tesla T4 with 4-bit NF4 quantization.

Measured peak allocated GPU memory:
- 0.5B base: approximately 0.48 GB.
- 0.5B fine-tuned: approximately 0.55 GB.
- 7B baseline: approximately 5.35 GB.

## 9. Offline Demonstration

The project includes `app/demo.py`.

It loads the Task 1 base model and adapter for CPU inference.

Run from the project root using:

    python app/demo.py

The required model files must be available locally.

The demonstration is experimental and must not be used for clinical decisions.

## 10. Environment Setup

Create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\activate

Install PyTorch separately according to the hardware and CUDA configuration.

Install project dependencies:

    pip install -r requirements.txt

## 11. Safety and Limitations

This project is intended only for research and academic demonstration.

It must not:
- Diagnose diseases.
- Recommend treatments.
- Calculate or modify medication doses.
- Replace healthcare professionals.
- Make autonomous clinical decisions.

Every generated output requires clinician review.

Known limitations:
1. Low abbreviation-resolution accuracy.
2. Poor performance on Indian medication abbreviations.
3. Small synthetic Task 2 dataset.
4. Poor Bengali generation quality after fine-tuning.
5. Significant omission and safety failures.
6. Preliminary annotations without independent clinical validation.
7. No fine-tuned Task 2 adversarial safety evaluation.

The system must not be used for real patient care.

## 12. Licensing and References

MeDAL: Wen, Z., Lu, X. and Reddy, S. (2020), MeDAL: Medical Abbreviation Disambiguation Dataset for Natural Language Understanding Pretraining.

Dataset: https://huggingface.co/datasets/McGill-NLP/medal

Base model: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

Large-model baseline: https://huggingface.co/Qwen/Qwen2.5-7B-Instruct

MeDAL redistribution is subject to its applicable source terms. Raw dataset files are not included in this repository. Qwen weights are subject to their respective model licences.

---

**Project status:** Experimental implementation completed.

**Clinical validation:** Not completed.

**Intended use:** Research and academic demonstration only.

## Trained Model Adapters

The project includes two fine-tuned QLoRA adapters:

- Task 1: Contextual Biomedical Abbreviation Resolution
- Task 2: Discharge Instruction Simplification (English and Bengali)

Download both trained adapters:

https://drive.google.com/file/d/1XG1ZvbpQwbJuuM7pcvTvx_FtpPYJYZ1z/view

The ZIP contains both adapter weights, configurations and tokenizer files.

Download and extract the ZIP before running the adapters.
