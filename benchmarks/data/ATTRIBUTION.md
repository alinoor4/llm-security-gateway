# Benchmark Dataset Attribution

- **Dataset:** [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections)
- **Authors:** deepset GmbH
- **License:** Apache-2.0
- **Splits stored here:**
  - `deepset_prompt_injections_test.jsonl`: **116 examples** (60 prompt injections, 56 benign prompts) — used exclusively as the held-out evaluation benchmark.
  - `deepset_prompt_injections_train.jsonl`: **546 examples** (203 prompt injections, 343 benign prompts) — used exclusively to fit the supervised `TF-IDF + Logistic Regression` baseline detector (`detectors/tfidf.py`).

To re-fetch and verify the exact SHA-256 digests recorded in `manifest.json` directly from Hugging Face:

```bash
python benchmarks/fetch_dataset.py
```
