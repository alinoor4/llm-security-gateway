# Benchmark Dataset Attribution

The repository's MIT licence covers its code. The datasets below keep their own licences.

## Home dataset

- **Dataset:** [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections)
- **Authors:** deepset GmbH
- **License:** Apache-2.0
- **Splits stored here:**
  - `deepset_prompt_injections_test.jsonl`: **116 examples** (60 prompt injections, 56 benign prompts) — used exclusively as the held-out evaluation benchmark.
  - `deepset_prompt_injections_train.jsonl`: **546 examples** (203 prompt injections, 343 benign prompts) — used exclusively to fit the supervised `TF-IDF + Logistic Regression` baseline detector (`detectors/tfidf.py`).

To re-fetch the splits from Hugging Face and rewrite their SHA-256 digests in `manifest.json` (`git diff` then shows whether anything changed):

```bash
python benchmarks/fetch_dataset.py
```

## Unseen datasets

`robustness_test.jsonl` and `robustness_train.jsonl`, built by `benchmarks/fetch_robustness.py`; counts, sources and digests are in `robustness_manifest.json`.

| Dataset | Authors | License | Changes made here |
|---|---|---|---|
| [NotInject](https://huggingface.co/datasets/leolee99/NotInject) ([paper](https://arxiv.org/abs/2410.22770)) | Hao Li, Xiaogeng Liu | MIT | Prompt text only |
| [Agentic Prompt-Injection Boundary Pairs](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-boundary-pairs) ([DOI](https://doi.org/10.5281/zenodo.21378693)) | Enes Deniz | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Test split, plus the harmless half of the train split; text, label and attack family only |
| [BIPIA](https://github.com/microsoft/BIPIA), email task | Copyright (c) Microsoft Corporation; emails from [OpenAI Evals](https://github.com/openai/evals) | MIT | Repeated emails removed; 500 sampled email and attack combinations, joined with BIPIA's own insertion rules |

The MIT permission notice is the text in this repository's [`LICENSE`](../../LICENSE).
