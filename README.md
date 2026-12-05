# Qwen2.5 Python LoRA experiments

Curate Python instruction pairs from Magicoder-OSS-Instruct-75K, fine-tune Qwen2.5-1.5B-Instruct with BF16 LoRA, and evaluate the base model and adapters on MBPP.

## Run the pipeline

Run the commands from the repository root. [pyproject.toml](pyproject.toml) records the Python and dependency versions used for these experiments. The pinned Qwen tokenizer must be available in the local Hugging Face cache. Keep `curation/score_cache/` available.

```bash
.venv/bin/python -m curation --token-budget 1024 --max-samples 5000 --seed 42 --html
```

The token budget applies to **one full prompt and completion after Qwen's chat template**. The defaults are 1,024 tokens, up to 5,000 examples, and seed 42. JSON logs and the final JSONL are always written. `--html` adds reports. Use `--no-notify-on-steps` to hide stage progress messages.

## Dataset filtering pipeline

```mermaid
flowchart TD
    M["Magicoder Python Data"] --> C["Contamination Filtering"]
    S["MBPP Score Cache"] --> C
    C --> B["Build Candidates with System Prompt"]
    B --> A["Raw Data Analysis"]
    A --> U["Completion Unwrapping"]
    U --> R["Prepared Data Analysis"]
    R --> F["Token Budget, Format, and AST Filtering"]
    F --> P["Seeded Random Sampling"]
    P --> O["SFT Dataset (sft.jsonl)"]

    classDef input fill:#e7effa,stroke:#577597,color:#172b46;
    classDef output fill:#e1f2e8,stroke:#4c8262,color:#173726;
    class M,S input;
    class O output;
```

- **Contamination.** The scorer normalizes text with Unicode NFKC, case folding, and whitespace normalization for exact matches. It compares the remaining prompts with MBPP using TF-IDF and GTE embeddings, retaining the highest cosine similarity per method. The preparation pipeline verifies Magicoder's ordered prompts against the cache and rejects rows at TF-IDF **0.45** or embedding **0.75** and above.
- **Completion preparation.** Unwrapping is limited to a single valid Python fence with no surrounding explanation and no detected prompt request for Markdown or explanation. Changed pairs are tokenized again. Completion checks verify Python syntax without running the code. Prompt requests are identified with English-language patterns, which can miss some wording.
- **Prompt construction.** After contamination filtering, each candidate receives the shared MBPP system message followed by the original Magicoder user message. The token budget covers the full chat. Markdown and explanation request checks inspect the user message.
- **Final selection.** After format, prompt-request, and token-budget checks, the AST rule rejects completions with module-level statements outside imports, function definitions, and class definitions. This catches example calls and assignments and can also reject useful global constants. The recorded strict run retained **4,138 of 7,898** candidates that met the other criteria. That run predates the shared system message in curation. [Strict filter report](curation/pipeline_runs/20261129T171050.655305Z/filtered.html)

## Outputs

Each execution writes to `curation/pipeline_runs/<kind>-<UTC-timestamp>/`. Set `--kind` to override the default prefix `pipeline`. [Browse the run used for the first LoRA experiment](curation/pipeline_runs/20261125T111027.671691Z/pipeline.json).

| File | Contents |
| --- | --- |
| `pipeline.json` | Dataset and tokenizer revisions, stage timings, and relative output paths |
| `contamination.json` | Scoring hash, thresholds, counts, and retained source indices |
| `raw_analysis.json`, `prepared_analysis.json` | Row measurements and summary statistics before and after unwrapping |
| `filtered.json` | Filter criteria and every eligible row's measurements |
| `selection.json` | Seed, sample limit, counts, and selected source indices |
| `sft.jsonl` | Final conversational `prompt` and `completion` pairs |

With `--html`, the run also contains contamination, raw analysis, prepared analysis, filtering, and selection reports. The three analysis reports share the same summary tables. The recorded run includes a [selection report](curation/pipeline_runs/20261125T111027.671691Z/selection.html) and the [final dataset](curation/pipeline_runs/20261125T111027.671691Z/sft.jsonl).

## Score cache

[`get_or_create_scores()`](curation/contamination_scorer.py) computes scores when the cache has no matching entry. Each `curation/score_cache/<scoring_hash>/` entry stores `config.json` and `scores.json`. The key includes the ordered input prompts, TF-IDF settings, scoring version, and embedding configuration. Thresholds, sample size, and seed can change while reusing the same scores.

When creating an embedding cache entry, supply the model ID, full revision, and effective encoder settings. Dataset metadata is recorded for provenance. The preparation pipeline uses its configured scoring hash and the Magicoder revision recorded there. The cache's optional HTML report shows the top 100 prompt pairs per similarity method.

## LoRA memory profiling

Run from the repository root with CUDA-enabled PyTorch, `trl`, `peft`, and the pinned Qwen model and tokenizer in the local Hugging Face cache. On Ubuntu or WSL, install the development headers for your Python version if Triton reports a missing `Python.h`.

```bash
.venv/bin/python -m memory.profile_training_memory --batch-size 4 --max-length 1024 --lora-rank 8
```

The profiler selects the longest examples by token count after applying Qwen's chat template and runs one BF16 LoRA optimizer step with adapters on `q_proj` and `v_proj`. The defaults are batch size 1, a 1,024-token training limit per example, and rank 8. Use `--dataset-path` to choose a different JSONL file.

Each run writes `memory_profile.json` and `memory_profile.html` to `memory_profile_runs/<UTC-timestamp>/`. The report includes the first forward's token count, trainable parameter counts, and CUDA memory measurements through the first optimizer step. The recorded batch-size-4 run used 3.775 GiB of peak allocated memory. [Recorded profile](memory_profile_runs/20261126T175635.330835Z/memory_profile.html)

## Train and evaluate

`train.py` trains for one epoch by default with batch size 4, rank 8 on `q_proj` and `v_proj`, and loss on completion tokens. It holds out 500 validation rows using split seed 42. Use `--smoke-test` to run 10 optimizer steps. Each run saves its config, trainer state, and local adapter under `training_runs/<kind>-<UTC-timestamp>/`.

The following experiment reuses the strict dataset and its split. `--add-system-prompt` applies the shared MBPP system message while preserving Magicoder user messages and completions. The longest example grows from 1,024 to 1,051 tokens, so the command raises the limit to keep every example intact.

```bash
.venv/bin/python train.py --kind strict-ast-system \
  --dataset-path curation/pipeline_runs/20261129T171050.655305Z/sft.jsonl \
  --add-system-prompt --max-length 1051
```

Install Benchmark Framework into the same environment with `uv pip install --python .venv/bin/python -e /path/to/benchmark_framework`. Start Docker and make `python:3.14-slim` available locally before evaluating. Use `--adapter` for a LoRA adapter, `--model-path` for a full local checkpoint, or omit both for the base model. Use `--limit 5` for a smoke test.

With the current Benchmark Framework, each completed task is appended to `records.jsonl` in the run directory. When the run finishes, the framework merges those records into `result.json` and generates the run HTML. Use `--experiment-dir` to choose the experiment. Its `report.html` compares completed runs.

```bash
.venv/bin/python evaluate_mbpp.py --kind baseline --limit 500
.venv/bin/python evaluate_mbpp.py --kind strict-ast-system --limit 500 \
  --adapter training_runs/<run>/adapter
```

Use `--prompt-mode one-example` to append the first standard test case to each task's user prompt. The default `zero-shot` mode gives the task and required function signatures. Both modes run all standard tests, including the visible example. The mode is recorded in `config.json`.

```bash
.venv/bin/python evaluate_mbpp.py --prompt-mode one-example --kind baseline-one-example --limit 500
.venv/bin/python evaluate_mbpp.py --prompt-mode one-example --kind strict-ast-system-one-example --limit 500 \
  --adapter training_runs/<run>/adapter
```

## Completed MBPP experiments

### Three-epoch LoRA run

Train on the strict dataset with `--epochs 3 --batch-size 4` in addition to the training options above. The original curation budget was 1,024 tokens. This training run uses 1,051 to accommodate the shared system message. The run saves one checkpoint per epoch and exports the adapter with the lowest validation loss to `adapter/`. Checkpoint weights are stored locally. [Training configuration](training_runs/strict-ast-system-3epoch-20261204T035455.358129Z/config.json)

| Checkpoint | Zero-shot pass@1 | One-example pass@1 |
| --- | ---: | ---: |
| Base model | 204/500 (40.8%) | 230/500 (46.0%) |
| Epoch 1, step 910 | 191/500 (38.2%) | 234/500 (46.8%) |
| Epoch 2, step 1820 | 196/500 (39.2%) | 234/500 (46.8%) |
| Epoch 3, step 2730 | 192/500 (38.4%) | 233/500 (46.6%) |

The three checkpoints were evaluated with vLLM CUDA Graphs on the same 500 tasks in each mode. Additional epochs produced no consistent improvement. Each checkpoint scored higher with a visible example. [Zero-shot results](experiments/mbpp-zero-shot/report.html) · [One-example results](experiments/mbpp-one-example/report.html)

### Inference speed

Install vLLM in a separate Python 3.14 environment with `uv pip install --python .venv-vllm/bin/python vllm --torch-backend=auto`. Install `datasets` and Benchmark Framework in that environment as well. Run the evaluator with `.venv-vllm/bin/python evaluate_mbpp.py --engine vllm` plus the same adapter, prompt mode, and experiment arguments. Add `--enforce-eager` to disable CUDA Graphs. vLLM processes up to 32 prompts per generation call.

The comparison used epoch 1, 50 zero-shot tasks, and WSL with 6 GiB of configured swap. All three runs agreed on each task's pass/fail result and passed 23 of 50 tasks. CUDA Graphs reduced total time by a factor of 2.28 compared with Transformers. [Speed comparison](experiments/mbpp-speed-50-swap6gib-final/report.html)

| Engine | Total time | Generation time |
| --- | ---: | ---: |
| Transformers | 260.12 s | 206.63 s |
| vLLM eager | 157.10 s | 53.00 s |
| vLLM CUDA Graphs | 113.93 s | 9.64 s |

### Zero-shot

These runs used the same 500 MBPP tasks, evaluation prompts, and generation settings. The adapter trained for one epoch with the evaluation system prompt.

| Run | Pass@1 | Raw Python | Raw Python and all tests passed |
| --- | ---: | ---: | ---: |
| [Base model](experiments/mbpp-zero-shot/benchmarks/baseline_20261127-154202-137530Z/report.html) | 204/500 (40.8%) | 0/500 (0%) | 0/500 |
| [Strict AST with shared system prompt](experiments/mbpp-zero-shot/benchmarks/strict-ast-system_20261129-191626-818281Z/report.html) | 186/500 (37.2%) | 500/500 (100%) | 186/500 |

Pass@1 measures the code tested after Markdown extraction. Raw Python measures the unmodified response and can include comments and example calls. Using the shared system message during training raised raw Python responses from 28 to 500 and reduced the number of passed tasks from 193 to 186. Three responses in the shared-system run contained module-level statements outside the AST allowlist. [Training config](training_runs/strict-ast-system-20261129T185439.553854Z/config.json)

### One-example

| Run | Pass@1 | Raw Python | Raw Python and all tests passed |
| --- | ---: | ---: | ---: |
| [Base model](experiments/mbpp-one-example/benchmarks/baseline-one-example_20261130-063320-354676Z/report.html) | 230/500 (46.0%) | 0/500 (0%) | 0/500 |
| [Strict AST with shared system prompt](experiments/mbpp-one-example/benchmarks/strict-ast-system-one-example_20261130-070959-398967Z/report.html) | 234/500 (46.8%) | 500/500 (100%) | 234/500 |

Showing one example raised Pass@1 by 5.2 percentage points for the base model and 9.6 points for the same LoRA adapter. The LoRA adapter passed four more tasks than the base model in one-example mode and returned raw Python on every task.

### Earlier zero-shot runs

These adapters used Qwen's default system message during training. Their detailed reports are in the local archive.

| Run | Pass@1 | Raw Python | Raw Python and all tests passed |
| --- | ---: | ---: | ---: |
| First LoRA | 202/500 (40.4%) | 291/500 (58.2%) | 117/500 |
| Top-level print filter | 198/500 (39.6%) | 175/500 (35.0%) | 68/500 |
| Strict AST filter | 193/500 (38.6%) | 28/500 (5.6%) | 13/500 |

Both strict AST adapters used the same 4,138 examples, split seed, and 910 optimizer steps.

## License

This repository's original code and documentation are licensed under the [MIT License](LICENSE). Third-party data and models retain their upstream licenses.

## Acknowledgments

- **Magicoder-OSS-Instruct-75K** by the iSE research group supplies the training examples. The included SFT data is a filtered and sampled Python subset with eligible completion code fences removed. [Dataset card and MIT license information](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K)
- **Mostly Basic Python Problems (MBPP)** by Google Research supplies reference prompts for contamination filtering and tasks for evaluation. The score reports reproduce selected reference prompts. [Dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Qwen2.5-1.5B-Instruct** by the Qwen team supplies the base model and tokenizer. [Model card and Apache-2.0 license information](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **GTE ModernBERT Base** by Alibaba's Tongyi Lab supplies embeddings for semantic overlap detection. [Model card and Apache-2.0 license information](https://huggingface.co/Alibaba-NLP/gte-modernbert-base)
