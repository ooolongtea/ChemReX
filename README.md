# ChemReX: Structure-Grounded Reaction-Record Construction from Drug-Discovery Patents

This is the `bibm2026-paper` source snapshot for the IEEE BIBM 2026 paper. It is based on the review snapshot `22d4cbf` and includes the inference pipeline, the Swern oxidation example, and evaluation artifacts. The ChemReX LoRA adapter weights and training code are planned for a future release. Model checkpoints are absent from this package.

ChemReX accepts a single experimental paragraph with a language tag (`zh` or `en`) and optional reaction scheme images. The pipeline extracts seven reaction fields and an ordered operation sequence, grounds compound identifiers to scheme-derived SMILES, and constructs reaction records with field-constraint checks and RXNMapper screening metadata.

## Install and run

Run the commands from the repository root. For text inference, compound standardization, validation, and evaluation, use Python 3.10 and install the text dependencies.

```bash
conda create -n retroparser python=3.10 -y
conda activate retroparser
pip install -r requirements.txt
python run_pipeline.py --help
```

### Text inference

The paper's extractor uses Qwen3-8B with the `qwen3-lora-08` adapter. To run it once you have the adapter, place the base model and adapter in `model/Qwen3-8B/` and `model/qwen3-lora-08/`, then use [the vLLM serving script](scripts/serve_vllm.sh) in an environment with vLLM installed.

```bash
bash scripts/serve_vllm.sh
```

To try the interface with an alternative model, copy [.env.example](.env.example) to `.env`, set `DEEPSEEK_API_KEY`, and run the following example with the DeepSeek preset. Metrics in the paper use the backbones and settings listed in its evaluation protocol.

```bash
python run_pipeline.py extract \
  --text "The mixture was stirred at room temperature for 2 h to afford compound 2a in 95% yield." \
  --language en --task both --preset deepseek-v4-pro --save extraction.json
```

### Scheme image inference

Use Python 3.9 for the image stack. Install MolScribe after the image requirements, which supply its runtime dependencies for the PyTorch version used here. PaddleOCR runs separately in a Conda environment named `paddle`.

```bash
conda create -n imgparser python=3.9 -y
conda activate imgparser
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements-imgparser.txt
pip install --no-deps molscribe==1.1.1

conda create -n paddle python=3.9 -y
conda run -n paddle python -m pip install paddlepaddle-gpu==3.3.1.post118 \
  -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html
conda run -n paddle python -m pip install paddleocr==3.5.0 paddlex==3.5.0 opencv-contrib-python shapely pyclipper
```

Supply the image checkpoints separately using these environment variables. `CHEMREX_MODELS_DIR` can point to a directory with the default filenames.

| Variable | Default filename |
| --- | --- |
| `MOLDETECT_CKPT` | `coref_best_hf.ckpt` |
| `MOLSCRIBE_CKPT` | `swin_base_char_aux_1m.pth` |
| `RXNSCRIBE_CKPT` | `pix2seq_reaction_full.ckpt` |

Run the image stage on the supplied diagram. The JSON output includes `dict_result`, the identifier-to-SMILES mapping used by the coreference stage.

```bash
conda run -n imgparser python run_pipeline.py image \
  --image-base examples/swern_oxidation --output image_result.json
```

### Worked example

[Swern oxidation](examples/swern_oxidation/example.md) provides the input paragraph, image, expected field values, and expected identifier-to-SMILES mapping. To run the example with the paper's extractor, first start vLLM and configure credentials for the standardization and coreference models in `.env`. Then use the example driver with the text and image environments.

```bash
RETROPARSER_PY="$(conda run -n retroparser python -c 'import sys; print(sys.executable)')" \
IMGPARSER_PY="$(conda run -n imgparser python -c 'import sys; print(sys.executable)')" \
  bash examples/swern_oxidation/run_full_pipeline.sh examples/swern_oxidation/input_coref.json
```

## Evaluation artifacts

- **Reaction fields and operation sequences.** The [run summary](eval/eval_reports/results_summary.md) records the main extraction scores in Table II. The [cross-lingual heatmap](eval/eval_reports/cross_lingual_heatmap.pdf) matches Fig. 3. The [grouped benchmark test split](data/seed-67-grouped/test.json) from the review snapshot is included for evaluation with your own model outputs. Fresh inference with the paper's extractor requires the matching LoRA adapter.
- **OpenExp identifier grounding.** The [experiment report](eval/end2end/experiment_report.md), [summary CSV](eval/end2end/outputs/grounding_eval_summary.csv), [per-sample scores](eval/end2end/outputs/grounding_eval_per_sample.jsonl), and [errors](eval/end2end/outputs/grounding_eval_errors.jsonl) cover Table III. The focused evaluation uses 500 samples and 1,085 text-present identifiers. The saved [gold annotations](data/gold/gold_annotations.jsonl) and [predictions](eval/end2end/pred/predictions.jsonl) let you recompute the scores without running the models.

```bash
python eval/end2end/run_grounding_eval.py \
  --gold-jsonl data/gold/gold_annotations.jsonl \
  --pred-jsonl eval/end2end/pred/predictions.jsonl \
  --text-only --dataset openexp_500_text_only \
  --output-dir results/grounding-recomputed
```

The saved reports and predictions come from the public repository history at `68c7d12`. The snapshot provides a source reference for the inference pipeline and saved evaluations. Full inference reproduction also requires the matching checkpoints and, where applicable, the original benchmark inputs and model services.

## Citation

```bibtex
@inproceedings{zhou2026chemrex,
  title = {{ChemReX}: Structure-Grounded Reaction-Record Construction from Drug-Discovery Patents},
  author = {Zhou, Xingyu and Zhang, Xiaohong and Xia, Yuqin and Guo, Tao and Gou, Jinhe and Zou, Haotian and Yan, Meng},
  booktitle = {2026 IEEE International Conference on Bioinformatics and Biomedicine (BIBM)},
  year = {2026}
}
```
