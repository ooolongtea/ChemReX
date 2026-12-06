<div align="center">

# ChemReX: Structure-Grounded Reaction-Record Construction from Drug-Discovery Patents

**Official Inference Pipeline and Evaluation Artifacts for IEEE BIBM 2026**

Xingyu Zhou, Xiaohong Zhang, Yuqin Xia, Tao Guo, Jinhe Gou, Haotian Zou, Meng Yan

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.9-3776AB.svg)](#environment-setup)
[![Framework](https://img.shields.io/badge/Inference-PyTorch%20%7C%20vLLM-EE4C2C.svg)](#environment-setup)

[Overview](#overview) · [Architecture](#architecture) · [Main Results](#main-results) · [Repository Structure](#repository-structure) · [Environment Setup](#environment-setup) · [Quickstart](#quickstart--worked-example) · [Reproducibility](#reproducing-paper-evaluations) · [Citation](#citation)

</div>

---

## Overview

Chemical synthesis procedures in drug-discovery patents frequently span bilingual (English and Chinese) experimental text and graphical reaction schemes, referring to key intermediates and products only through alphanumeric identifiers (e.g., `1a`, `compound 3a`, `<2a>`) whose molecular structures appear in accompanying figures.

**ChemReX** is a modular, structure-grounded reaction-record construction framework that takes an experimental paragraph with a language tag (`en` or `zh`) and optional reaction scheme images, and produces validated, SMILES-grounded reaction records:

- **Bilingual Structured Text Extraction (M1):** Extracts seven structured reaction fields (`REACTION_PRODUCT`, `STARTING_MATERIAL`, `REAGENT_CATALYST`, `SOLVENT`, `TEMPERATURE`, `TIME`, `YIELD_PERCENT`) and an ordered procedural operation sequence (`ACTION`).
- **Scheme Image Mining (M2):** Detects molecular structures and figure labels from reaction schemes, performs optical chemical structure recognition (OCSR) and label OCR, and constructs an image-side `identifier → SMILES` dictionary alongside reaction scheme structures.
- **Compound Standardization & Cross-Modal Coreference (M3):** Standardizes named chemical entities via a name-to-SMILES cascade (LLM normalization + OPSIN / PubChem / CIR) and resolves text-side alphanumeric identifiers against the image-side dictionary.
- **Validation-Aware Record Construction (M4):** Applies advisory field-constraint checks together with RXNMapper atom-mapping screening and conservative local participant correction.

---

## Architecture


| Module                                  | CLI Subcommand         | Core Components                                                                                             | Source Directory                                                                       |
| :-------------------------------------- | :--------------------- | :---------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- |
| **M1 — Text Extraction**               | `extract`              | Qwen3-8B + LoRA (`qwen3-lora-08`) via vLLM, or OpenAI-compatible API presets; bilingual `v1` prompts        | [`pipeline/extraction/`](pipeline/extraction/)                                         |
| **M2 — Scheme Image Mining**           | `image`                | MolDetect (molecule/label detection), MolScribe (OCSR), PaddleOCR (label OCR), RxnScribe (reaction schemes) | [`pipeline/image/`](pipeline/image/)                                                   |
| **M3 — Standardization & Coreference** | `standardize`, `coref` | LLM name normalization + OPSIN / PubChem / CIR cascade;`ID → SMILES` coreference resolution                | [`pipeline/standardize/`](pipeline/standardize/), [`pipeline/coref/`](pipeline/coref/) |
| **M4 — Reaction Validation**           | `validate`             | Advisory field-constraint checks + RXNMapper mapping-guided screening and conservative participant repair   | [`pipeline/validation/`](pipeline/validation/)                                         |
| **Orchestrator**                        | `chain`                | Lazy, modular execution of any subset (`extract+image+coref+validate`) on a single text segment             | [`run_pipeline.py`](run_pipeline.py), [`pipeline/pipeline.py`](pipeline/pipeline.py)   |

---

## Main Results

### 1. Bilingual Reaction Field (NER) & Operation Sequence (Action) Extraction

Evaluated using the unified evaluator ([`eval/eval.py`](eval/eval.py)) across 7 NER fields and procedural action sequences (BERTScore computed with `FacebookAI/xlm-roberta-large`, `num_layers=17`). These results correspond to **Table II** and **Fig. 3** in the paper; full breakdowns are archived in [`eval/eval_reports/results_summary.md`](eval/eval_reports/results_summary.md) and [`eval/eval_reports/cross_lingual_heatmap.pdf`](eval/eval_reports/cross_lingual_heatmap.pdf).


| Model                        | NER Avg F1 (%) | EN Avg F1 (%) | ZH Avg F1 (%) | Action BLEU-4 (%) | Action EM (%) | BERTScore F1 (%) |
| :--------------------------- | :------------: | :-----------: | :-----------: | :---------------: | :-----------: | :--------------: |
| ChemLLM-7B-SFT               |     66.47     |     61.19     |     71.41     |       24.80       |     5.06     |      90.23      |
| ChemDFM-v1.5-8B              |     67.72     |     70.72     |     64.02     |       17.35       |     0.29     |      86.73      |
| Qwen-Plus                    |     65.16     |     61.23     |     68.89     |       36.69       |     18.61     |      91.56      |
| DeepSeek-V4-Pro              |     72.77     |     73.10     |     71.93     |       35.58       |     12.65     |      94.00      |
| DeepSeek-V3                  |     73.88     |     71.60     |     75.87     |       45.37       |     26.24     |      92.95      |
| GPT-4o                       |     74.52     |     74.13     |     74.37     |       43.18       |     21.23     |      93.17      |
| Qwen3-8B Base                |     76.76     |     75.78     |     77.34     |       40.67       |     13.42     |      93.36      |
| Qwen3-8B + ReactionSeek      |     82.61     |     84.23     |     80.32     |        —        |      —      |        —        |
| Qwen3-8B LoRA + ReactionSeek |     91.78     |     93.04     |     90.17     |        —        |      —      |        —        |
| **ChemReX (Qwen3-8B LoRA)**  |   **92.86**   |   **93.85**   |   **91.53**   |     **83.24**     |   **55.20**   |    **98.86**    |

<details>
<summary><b>Per-Field NER F1 (%) Breakdown across the 7 Reaction Fields</b></summary>


| Model                        |  Product  | Starting Material | Reagent/Catalyst |  Solvent  | Temperature |   Time   |   Yield   |
| :--------------------------- | :-------: | :---------------: | :--------------: | :-------: | :---------: | :-------: | :-------: |
| ChemLLM-7B-SFT               |   73.70   |       67.20       |      50.26      |   71.96   |    51.09    |   73.74   |   77.30   |
| ChemDFM-v1.5-8B              |   77.04   |       56.00       |      51.74      |   71.41   |    62.30    |   75.43   |   80.14   |
| Qwen-Plus                    |   88.94   |       71.41       |      57.93      |   74.45   |    57.38    |   63.24   |   42.79   |
| DeepSeek-V4-Pro              |   89.14   |       65.16       |      56.69      |   74.49   |    59.13    |   66.82   |   97.95   |
| DeepSeek-V3                  |   87.25   |       79.28       |      46.28      |   69.00   |    68.86    |   71.86   |   94.62   |
| GPT-4o                       |   87.33   |       78.47       |      60.88      |   74.46   |    67.66    |   67.04   |   85.81   |
| Qwen3-8B Base                |   84.92   |       78.97       |      68.52      |   74.38   |    71.67    |   77.63   |   81.24   |
| Qwen3-8B + ReactionSeek      |   85.44   |       85.65       |      71.37      |   83.98   |    74.77    |   83.99   |   93.04   |
| Qwen3-8B LoRA + ReactionSeek |   93.68   |       93.37       |      86.15      |   92.64   |    88.12    |   89.66   |   98.85   |
| **ChemReX (Qwen3-8B LoRA)**  | **94.72** |     **94.40**     |    **87.57**    | **93.03** |  **91.04**  | **90.41** | **98.87** |

</details>

### 2. End-to-End Structure Grounding on OpenExp-500

Evaluates the full cross-modal grounding chain (`text identifier → figure label → molecule box → OCSR SMILES`) on **500 reactions** containing **1,085 text-present compound identifiers** spanning three citation styles (`dollar`, `compound`, and `angle`). Corresponds to **Table III** in the paper; see [`eval/end2end/experiment_report.md`](eval/end2end/experiment_report.md) and [`eval/end2end/outputs/grounding_eval_summary.csv`](eval/end2end/outputs/grounding_eval_summary.csv).


| Evaluation Stage                     | Precision (%) | Recall (%) | F1 / Accuracy (%) | Notes                                                          |
| :----------------------------------- | :-----------: | :--------: | :---------------: | :------------------------------------------------------------- |
| Text Identifier Recognition (M1)     |     89.40     |   96.41   |       92.77       | Normalized identifier set                                      |
| Figure Label Detection (M2)          |    100.00    |   98.53   |       99.26       | IoU ≥ 0.5 + center-point fallback                             |
| Figure Label OCR (M2)                |      —      |     —     |      100.00      | Exact Match (CER = 0.0000)                                     |
| Molecule Box Detection (M2)          |     99.72     |   98.25   |       98.98       | Greedy matching at IoU ≥ 0.5                                  |
| Label → Molecule Link (M2)          |     99.72     |   98.25   |       98.98       | Joint label & box match                                        |
| OCSR on Matched Boxes (M2)           |      —      |     —     |   79.88 / 91.36   | Strict isomeric / Relaxed non-isomeric EM (97.64% RDKit valid) |
| **ID → SMILES Grounding (Primary)** |   **81.36**   | **77.24** |     **79.24**     | Strict canonical F1 (Relaxed F1 =**81.28%**)                   |
| **Strict End-to-End Accuracy**       |      —      |     —     |     **77.14**     | Full chain verified (837 / 1,085 identifiers)                  |

### 3. Grouped Bilingual Benchmark Split & Leakage Audit

The bilingual multi-task corpus aggregates **82,748** reaction-level instances from CPREX, USPTO-ORD, and CHEMU using `GroupShuffleSplit` on `group_id` (`seed=67`), with **zero exact text, record ID, group ID, or patent ID overlap** across splits ([`data/seed-67-grouped/dataset_stats.json`](data/seed-67-grouped/dataset_stats.json), [`data/seed-67-grouped/leakage_audit.json`](data/seed-67-grouped/leakage_audit.json)).


| Split | Total | NER | Action | EN | ZH | CPREX | USPTO-ORD | CHEMU | File |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Train | 66,281 | 33,659 | 32,622 | 31,515 | 34,766 | 34,766 | 30,482 | 1,033 | [`train.json.gz`](data/seed-67-grouped/train.json.gz) |
| Valid | 8,197 | 4,162 | 4,035 | 4,017 | 4,180 | 4,180 | 3,890 | 127 | [`valid.json`](data/seed-67-grouped/valid.json) |
| Test | 8,270 | 4,199 | 4,071 | 3,970 | 4,300 | 4,300 | 3,842 | 128 | [`test.json`](data/seed-67-grouped/test.json) |

To use the training split as JSON, run `gzip -dk data/seed-67-grouped/train.json.gz`.

---

## Repository Structure

```text
ChemReX/
├── run_pipeline.py                      # Unified CLI entry point (extract / image / standardize / coref / validate / chain)
├── config.py                            # Central configuration, model presets, and checkpoint paths
├── .env.example                         # Environment template for API keys and module defaults
├── requirements.txt                     # Core text/validation/evaluation dependencies (Python 3.10)
├── requirements-imgparser.txt           # Pinned OCSR & detection stack for M2 (Python 3.9)
├── scripts/
│   └── serve_vllm.sh                    # vLLM OpenAI-compatible server for Qwen3-8B + qwen3-lora-08
├── pipeline/
│   ├── pipeline.py                      # Modular ChemReXPipeline orchestrator
│   ├── extraction/                      # M1: NER + Action extraction, parsers, and EN/ZH prompts
│   ├── image/                           # M2: MolDetect, RxnScribe, MolScribe wrapper, and PaddleOCR bridge
│   ├── standardize/                     # M3a: Compound name standardization & name → SMILES cascade
│   ├── coref/                           # M3b: Identifier → image SMILES coreference resolution
│   ├── validation/                      # M4: Field-constraint checks & RXNMapper consistency screening
│   └── prompts/                         # Prompt templates for standardization and coreference
├── examples/
│   └── swern_oxidation/                 # End-to-end worked example (text, scheme image, gold mapping, driver script)
├── data/
│   ├── seed-67-grouped/                 # Grouped train, validation, and test splits with split statistics and overlap audit
│   └── gold/gold_annotations.jsonl      # OpenExp-500 gold annotations (500 records)
└── eval/
    ├── eval.py                          # Canonical NER + Action metric computation
    ├── evaluate.py                      # Local HF/LoRA and external API benchmark evaluation driver
    ├── verify_metrics.py                # Recompute NER/Action metrics from saved predictions.jsonl
    ├── reproduce_lora.sh                # vLLM batch evaluation helper for Qwen3-8B / LoRA models
    ├── reactionseek_run/                # ReactionSeek baseline adaptation and metric recomputation
    ├── eval_reports/                    # Table II summary (results_summary.md) & Fig. 3 (cross_lingual_heatmap.pdf)
    └── end2end/                         # Table III OpenExp-500 grounding evaluator, predictions, and report
```

---

## Environment Setup

ChemReX decouples the lightweight text/validation stack (`retroparser`, Python 3.10) from the version-sensitive image recognition stack (`imgparser` and `paddle`, Python 3.9). If you only need text extraction, standardization, validation, or offline evaluation, the image environments are optional.

### 1. Core Text, Validation & Evaluation Environment

Run all commands from the repository root:

```bash
conda create -n retroparser python=3.10 -y
conda activate retroparser
pip install -r requirements.txt
python run_pipeline.py --help
```

> Install a CUDA-compatible PyTorch build matching your GPU driver if running local Hugging Face evaluation or GPU-accelerated RXNMapper.

### 2. Configuring the M1 Extractor

#### Option A: Paper Extractor (`Qwen3-8B` + `qwen3-lora-08` via vLLM)

Once you have the base model and LoRA adapter, place them under `model/Qwen3-8B/` and `model/qwen3-lora-08/` (or override via `MODEL_PATH` / `LORA_08_PATH`), install vLLM, and launch the local OpenAI-compatible server using [`scripts/serve_vllm.sh`](scripts/serve_vllm.sh):

```bash
bash scripts/serve_vllm.sh
```

This serves `qwen3-lora-08` at `http://localhost:8050/v1` (default API key `dummy-token`), matching the default `qwen3-lora-08` preset in [`config.py`](config.py).

#### Option B: External OpenAI-Compatible API

To run the interface with an external API model (e.g., `deepseek-v4-pro` or `chatgpt`), copy [`.env.example`](.env.example) to `.env` and populate your API credentials (`DEEPSEEK_API_KEY` and/or `CHATGPT_API_KEY`):

```bash
cp .env.example .env
```

> Metrics reported in the paper follow the specific backbones and decoding protocols detailed in the manuscript and [`eval/eval_reports/results_summary.md`](eval/eval_reports/results_summary.md).

### 3. Optional Scheme Image Environments (M2)

The image module requires Python 3.9 with pinned versions for MolDetect, RxnScribe, and MolScribe, plus a separate `paddle` environment for PaddleOCR:

```bash
# Image detection & OCSR environment
conda create -n imgparser python=3.9 -y
conda activate imgparser
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-imgparser.txt
pip install --no-deps molscribe==1.1.1

# Isolated PaddleOCR environment (invoked via `conda run -n paddle`)
conda create -n paddle python=3.9 -y
conda run -n paddle python -m pip install paddlepaddle-gpu==3.3.1.post118 \
  -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html
conda run -n paddle python -m pip install paddleocr==3.5.0 paddlex==3.5.0 opencv-contrib-python shapely pyclipper
```

Provide the external image model checkpoints via environment variables, or place all three files in a single directory referenced by `CHEMREX_MODELS_DIR` (defaults to `~/.retro_parser_models`):


| Environment Variable | Default Filename             | Component                                         |
| :------------------- | :--------------------------- | :------------------------------------------------ |
| `MOLDETECT_CKPT`     | `coref_best_hf.ckpt`         | Molecule & identifier label detection (MolDetect) |
| `MOLSCRIBE_CKPT`     | `swin_base_char_aux_1m.pth`  | Molecular structure OCSR (MolScribe)              |
| `RXNSCRIBE_CKPT`     | `pix2seq_reaction_full.ckpt` | Reaction scheme recognition (RxnScribe)           |

---

## Quickstart & Worked Example

### Modular CLI Usage

Each stage of ChemReX can be invoked independently or chained via [`run_pipeline.py`](run_pipeline.py):

```bash
# M1: Extract 7 NER fields and ordered actions from a single paragraph
python run_pipeline.py extract \
  --text "The mixture was stirred at room temperature for 2 h to afford compound 2a in 95% yield." \
  --language en --task both --preset deepseek-v4-pro --save extraction.json

# M2: Mine compound dictionary (ID → SMILES) and reaction schemes from images
conda run -n imgparser python run_pipeline.py image \
  --image-base examples/swern_oxidation --output image_result.json

# M3: Standardize compounds and resolve text identifiers against the image dictionary
python run_pipeline.py coref \
  --ner-result extraction.json --dict-result dict_result.json --output coref.json

# M4: Run field-constraint checks and RXNMapper screening
python run_pipeline.py validate \
  --ner-result coref.json --output validated.json

# Single-environment chained execution (omit `image` when running text-only)
python run_pipeline.py chain \
  --text "..." --language en --chain extract+coref+validate --output result.json
```

### Worked Example: Swern Oxidation

[`examples/swern_oxidation/example.md`](examples/swern_oxidation/example.md) provides a complete end-to-end reference case where the experimental text refers to the alcohol substrate as **`1a`** (`5-phenyl-1-pentanol`) and the aldehyde product as **`2a`** (`5-phenylpentanal`), requiring cross-modal grounding to the reaction scheme below to construct `OCCCCCc1ccccc1>>O=CCCCCc1ccccc1`:

<p align="center">
  <img src="examples/swern_oxidation/images/reaction.png" alt="Swern oxidation worked example scheme (1a -> 2a)" width="540" />
</p>

After starting the vLLM server (`bash scripts/serve_vllm.sh`) and configuring credentials for M3 standardization/coreference in `.env`, run the two-environment driver script:

```bash
RETROPARSER_PY="$(conda run -n retroparser python -c 'import sys; print(sys.executable)')" \
IMGPARSER_PY="$(conda run -n imgparser python -c 'import sys; print(sys.executable)')" \
  bash examples/swern_oxidation/run_full_pipeline.sh examples/swern_oxidation/input_coref.json
```

Outputs are written sequentially (`image_result.json`, `dict_result.json`, `1_extraction.json`, `2_standardized.json`, `3_coref.json`, `4_validated.json`) for inspection at every stage.

---

## Reproducing Paper Evaluations

### 1. Recomputing OpenExp-500 Grounding Metrics (Table III — No Model Calls Required)

The saved gold annotations ([`data/gold/gold_annotations.jsonl`](data/gold/gold_annotations.jsonl)) and merged M1+M2+M3 predictions ([`eval/end2end/pred/predictions.jsonl`](eval/end2end/pred/predictions.jsonl)) allow immediate offline verification of all 11 grounding metrics and error attributions in Table III:

```bash
python eval/end2end/run_grounding_eval.py \
  --gold-jsonl data/gold/gold_annotations.jsonl \
  --pred-jsonl eval/end2end/pred/predictions.jsonl \
  --text-only --dataset openexp_500_text_only \
  --output-dir results/grounding-recomputed
```

This writes `grounding_eval_summary.csv`, `grounding_eval_per_sample.jsonl`, and `grounding_eval_errors.jsonl` matching the archived outputs in [`eval/end2end/outputs/`](eval/end2end/outputs/).

### 2. Bilingual NER & Action Evaluation (Table II & Fig. 3)

The commands below use the current test split of 8,270 instances with updated Chinese NER annotations. A subset of test examples was used to calibrate the annotation prompts and judge selection. To reproduce the paper results, use the test split from the paper release. [Current test split](data/seed-67-grouped/test.json) · [Paper test split](https://github.com/ooolongtea/ChemReX/blob/0fe4aaab8505db1d6372d701da7e098a4471a326/data/seed-67-grouped/test.json)

- **Evaluate a local Qwen3-8B + LoRA checkpoint:**

```bash
python eval/evaluate.py \
  --model_type lora \
  --base_model_path model/Qwen3-8B \
  --adapter_path model/qwen3-lora-08 \
  --data data/seed-67-grouped/test.json \
  --save_predictions
```

- **Evaluate an external OpenAI-compatible model:**

```bash
python eval/evaluate.py \
  --model_type external \
  --external_model deepseek-v4-pro \
  --data data/seed-67-grouped/test.json \
  --save_predictions
```

- **Recompute metrics from any saved `predictions.jsonl`:**

```bash
python eval/verify_metrics.py \
  results/<experiment>/predictions.jsonl \
  --data data/seed-67-grouped/test.json
```

> Fresh inference reproduction of Table II and Table III requires the corresponding model checkpoints and external API/service configurations. Pre-computed evaluation summaries and figure artifacts are preserved under [`eval/eval_reports/`](eval/eval_reports/) and [`eval/end2end/outputs/`](eval/end2end/outputs/).

---

## Citation

If you find ChemReX useful in your research, please cite our IEEE BIBM 2026 paper:

```bibtex
@inproceedings{zhou2026chemrex,
  title     = {{ChemReX}: Structure-Grounded Reaction-Record Construction from Drug-Discovery Patents},
  author    = {Zhou, Xingyu and Zhang, Xiaohong and Xia, Yuqin and Guo, Tao and Gou, Jinhe and Zou, Haotian and Yan, Meng},
  booktitle = {2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year      = {2026}
}
```

---

## Acknowledgements

ChemReX builds upon and integrates several open-source projects from the chemical informatics and vision-language communities, including [Qwen3](https://github.com/QwenLM/Qwen3), [vLLM](https://github.com/vllm-project/vllm), [MolDetect & RxnScribe](https://github.com/thomas0809/RxnScribe) (vendored under `pipeline/image/` under the MIT License), [MolScribe](https://github.com/thomas0809/MolScribe), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), [OPSIN](https://github.com/dan2097/opsin), [RDKit](https://www.rdkit.org/), and [RXNMapper](https://github.com/rxn4chemistry/rxnmapper).
