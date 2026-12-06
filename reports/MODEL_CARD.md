# Model Card: Healthcare-SLM Task 1

## 1. Model Overview
- Model: Qwen2.5-0.5B-Instruct
- Parameters: Approximately 503 million
- Task: Contextual biomedical abbreviation resolution
- Fine-tuning: QLoRA
- Quantization: 4-bit NF4
- Compute dtype: FP16
- Base model: Qwen/Qwen2.5-0.5B-Instruct

## 2. Intended Use
This model is an experimental assistant for identifying possible
expansions of biomedical abbreviations from supplied text context.

It is intended for research and demonstration purposes only.
It is not a diagnostic system or clinical decision-support system.
All generated outputs require qualified clinician review.

## 3. Training Data
- Dataset: MeDAL (Medical Abbreviation Disambiguation Dataset)
- Source: McGill-NLP / Zenodo
- Training subset: 5,000 examples
- Validation subset: 500 examples
- Epochs: 1
- Data preparation: Grouped splitting using ABSTRACT_ID hashing
- Cross-split ABSTRACT_ID overlap: Zero

The dataset contains biomedical literature examples and may not
represent real-world Indian hospital documentation.

## 4. Training Method
- Parameter-efficient fine-tuning using LoRA.
- 4-bit NF4 quantization.
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Target modules: q_proj, k_proj, v_proj, o_proj,
  gate_proj, up_proj and down_proj.
- Best validation loss: 1.2256

## 5. Evaluation Results

### MeDAL: Same 100-example comparison sample

| Model | Exact-match accuracy |
|---|---:|
| Base Qwen2.5-0.5B | 1% |
| Fine-tuned Qwen2.5-0.5B | 19% |
| Qwen2.5-7B-Instruct | 31% |

The fine-tuned model achieved 19% exact-match accuracy on this
sample. The 7B baseline achieved 31%.

The 100-example evaluation is preliminary and does not represent
full-test-set performance.

### Indian abbreviation test set
- Test examples: 100
- Fine-tuned model strict accuracy: 13%
- Base model strict accuracy: 2%
- Dataset: Synthetic, source-referenced Indian clinical examples
- Independent clinician validation: Pending

### Simple frequency baseline
- Full grouped MeDAL test set: 500,681 examples
- Exact-match accuracy: 34.29%

This result uses a different evaluation size and must not be
directly compared with the 100-example model evaluations.

## 6. Efficiency
- Evaluation GPU: NVIDIA Tesla T4
- Fine-tuned model peak evaluation GPU memory: Approximately 0.52 GB
- Quantization: 4-bit NF4
- Measured memory is specific to the evaluation setup and
  does not establish CPU deployment performance.

## 7. Limitations
- Limited fine-tuning sample size.
- Low exact-match accuracy on the evaluated MeDAL sample.
- Indian test set is synthetic and not independently clinician-validated.
- Biomedical literature differs from real clinical notes and prescriptions.
- Abbreviations can have multiple meanings depending on context.
- The model may produce incorrect or unsupported expansions.
- No claim of clinical safety or real-world clinical effectiveness.

## 8. Safety and Restrictions
- Do not use for diagnosis or treatment recommendations.
- Do not use for medication dose calculations or modifications.
- Do not use outputs without qualified clinician review.
- Do not treat generated expansions as verified medical facts.

## 9. Responsible Use
This model is an academic prototype. It must not be used
independently in patient care or production clinical workflows.

## 10. Licence and Attribution
Base model: Qwen2.5-0.5B-Instruct.
Dataset: MeDAL.

Refer to the original model and dataset repositories for their
respective licence and usage conditions. Dataset redistribution
rights have not been independently established.