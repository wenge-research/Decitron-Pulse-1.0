---
license: apache-2.0
language:
  - en
tags:
  - decision-index
  - classification
  - ensemble
  - gemma
  - qwen
base_model:
  - MachinePulseAI/karpo-decision-31B
  - PelaAI/KnowLine-31B-Gen2
  - tardellirs/duumvir-decider
  - vllm-sr/d3-ultra
  - tattrongvu/Jeffan-27B-1211
---

# Decitron Pulse 1.0

This text decision engine uses two model families on one GPU. It consumes a state and a dictionary of `choice` or `noul` questions. It returns a distribution and the leading option for each choice, and the probability of true for each yes/no question.

## Get the weights on GitHub

This mirror is based on [Hugging Face revision `f61eb86`](https://huggingface.co/wenge-research/Decitron-Pulse-1.0/tree/f61eb8628fc2c880e23d33f1edd930b17d85d3cf). The GitHub edition adds these instructions and a restore tool. It stores the 3,481,362,592-byte adapter in seven parts in [Release v1.0](https://github.com/wenge-research/Decitron-Pulse-1.0/releases/tag/v1.0). The source archive alone does not include the adapter.

From the repository root, run the following before the [reproduction steps](#reproduce). Use Python 3.9+ and the [GitHub CLI](https://cli.github.com/) signed in with read access to the release.

```bash
python3 tools/restore_delta.py
```

For offline use, download all seven `delta.safetensors.part-*` files into one directory, then run `python3 tools/restore_delta.py --parts-dir /path/to/parts`. The tool checks each part and verifies the reconstructed file against the original [reviewer manifest](models/part-qreview/reviewer.json) before installing it at `models/part-qreview/delta.safetensors`. Allow 7 GB of free disk space for the parts and assembled adapter. The five upstream model snapshots are separate downloads, as described below.

## Evidence

The public 0.3 run was recorded under the engine identifier `Decitron-pulse`. The Decitron Pulse 1.0 release preserves the evaluated inference code, weights, configuration and all six original run files.

| Public 0.3 | Value |
|---|---:|
| Decision Index | 75.95 |
| Runner records | 140,620 |
| Scored requests | 140,178 |
| Unsupported across all requests | 0 |
| Unsupported among scored requests | 0 |
| Runner errors | 0 |
| Successful request mean / median / P80 | 385.1 / 171.1 / 473.3 ms |

Each invocation used one NVIDIA RTX PRO 6000 Blackwell Server Edition and a single process. The latency row uses all successful requests, including those outside the scoring set. It includes rendering, tokenization, routing, forwards, probability calculations and synchronization. Loading and warmup are excluded. The kit's own latency summary is preserved in `scores.json`. The complete results file was checked against the frozen inputs and scored again with a separate copy of the pinned official kit. The score artifacts agreed after ignoring the generation timestamp.

After a runtime interruption, the official pipeline resumed from complete records copied byte for byte. Each session used one RTX PRO 6000, one process and identical engine, model, kit and configuration pins. Verified prefixes of the final results file include 79,084 rows (SHA-256 `76b68f0b9e40111bfd19f3232a4b7af2b1b6788b013092d12e7c264cc85d3fcf`). In status.json the per-status counts and elapsed time cover the last invocation. The completed count spans all invocations. The score and timing distribution use the combined original records.


The weights, reviewer order and confidence thresholds were selected using development replays of public 0.3 predictions. This result describes a validation suite used for tuning. Scores on unseen data can differ. The [Decision Index maintainers](https://github.com/apolinario/decision-index#submitting-a-model-to-the-leaderboard) evaluate private Full performance and latency separately. The deployed engine has no answer keys, task IDs, lookup tables of predictions or cross-request caches.

## Shared decoders

Gemma uses [MachinePulseAI/karpo-decision-31B](https://huggingface.co/MachinePulseAI/karpo-decision-31B/tree/b8e6fd7463cea8662c556d6257955d7ef9c10d19) and the low-rank [tardellirs/duumvir-decider](https://huggingface.co/tardellirs/duumvir-decider/tree/2931a822d9add1014e73959bb649864528110104) adapter for the [PelaAI/KnowLine-31B-Gen2](https://huggingface.co/PelaAI/KnowLine-31B-Gen2/tree/fd99a9ed2255d8a67dd47a44cc429e638f611593) reviewer. The shared Karpo weights use rowwise FP8. The BF16 corrections cover 410 projections and include KnowLine's final normalization. The KnowLine layout and prompt code come from its pinned upstream distribution.

Qwen retains the native FP8 projections of [Jeffan-27B-1211](https://huggingface.co/tattrongvu/Jeffan-27B-1211/tree/f0ce7043ca32ebfe6613615e573a5010bda7228a). [D3 Ultra](https://huggingface.co/vllm-sr/d3-ultra/tree/3ac9ff15579ca9193a0d44f4fa9056f2ea62731d) uses an approximation on top of that decoder. Loading D3 first restores its original tokenizer, embeddings, normalization, small tensors, prompt, readout, temperature and prefix-bidirectional state handling. Its large projections are then released. Loading Jeffan lets us bind D3 to 257 shared FP8 operations covering 400 projections across 64 layers. Jeffan uses its own noncausal full-attention layout. The two readers have separate execution state.

The [CPU extractor](tools/rebuild_reviewer.py) computes `Δ = W_Jeffan − W_D3`. It collects Jeffan activations on 32 synthetic prompts without labels, totaling 5,024 tokens. For input matrix `X` with width `d`, the metric is `C = XᵀX + 0.1 tr(XᵀX) I / d`. A seeded randomized range finder with two power steps estimates the leading output subspace of `Δ C Δᵀ`. Balanced BF16 factors of rank 256 represent `BA ≈ U(UᵀΔ)`. Serving D3 applies `FP8_Jeffan(x) − B(Ax)` with the original activation for the low-rank branch. The sign is reversed at binding time. This reuses a Jeffan-calibrated subspace and does not optimize directly for D3 activations. Quantization and rank reduction can both change decisions or confidence.

The adapter contains 1,740,636,160 factor parameters, in `models/part-qreview/delta.safetensors` (3,481,362,592 bytes, SHA-256 `aa75e7e4bffede2cdad322366a4ad7d9148754d2d97e40a46a8a084e40b26988`). The other required file in that directory is [reviewer.json](reviewer.json). The manifest records the original extraction direction and auxiliary hashes for provenance. Serving obtains model-specific tensors and tokenizers from both pinned upstream checkpoints. Only one set of large projections per family remains resident.

## Probability voting

Let `G` and `Q` be the two families' normalized distributions for one question. All options are aligned by ID. For yes/no fields the two options are false and true. A short request has at most four questions and at most 4,000 characters. Confidence is the smallest maximum probability across its questions. A margin is the smallest difference between the top two options across questions.

1. Run Karpo. On short requests with Karpo confidence below 0.90, ask KnowLine. Combine them as `G = 0.60 Karpo + 0.40 KnowLine`. Otherwise use Karpo alone.
2. Run Jeffan. With an available Gemma vote, queries above 1,600,000 characters or 64 questions bypass Qwen. The latter limit coincides with the global question cap. The general Gemma margin test cannot trigger at equal family weights.
3. Review with D3 when the request is short, Jeffan confidence is below 0.98 and the margin of `G + 0.60 Jeffan` is at most 0.40 plus a 1e-10 tolerance. This last test applies when G exists. Use `Q = 0.60 Jeffan + 0.40 D3` on review, and Jeffan alone otherwise.
4. Average `G` and `Q`. With all readers present, Karpo, KnowLine, Jeffan and D3 receive 30%, 20%, 30% and 20%. A single available reader receives its whole family's vote. If only one family is available, return that distribution.

Each reached reader scores every question. If Karpo declines a short request, try KnowLine. If Jeffan declines, try D3 even on a long request. If all available paths decline, report unsupported. The margin test bounds changes to the leading option. Skipping a review can still affect confidence and ranking across requests. The size and confidence gates are empirical. The character count uses the raw string state or Python's default JSON rendering for a non-string state, plus the default JSON rendering of the questions. See [pulse_vote.py](pulse_vote.py) and [pulse.json](pulse.json).

## Capacity

| Limit | Value |
|---|---:|
| Questions per request | 1–64 |
| Options per choice | 2–255 |
| Request proxy tokens | 160,000 |
| Karpo tokens per sequence | 32,768 |
| KnowLine tokens per question / request | 8,192 / 16,384 |
| D3 Ultra nominal pack / maximum item | 8,192 / 32,768 |
| Jeffan nominal pack / maximum item | 4,096 / 32,768 |

When an item exceeds the nominal Qwen pack budget, the request is repacked using the higher item cap. The engine never truncates the state or a question. These are model and packing limits, separate from the gates. The engine does not support vision or free-form generation.

## Reproduce

The target is Linux x86-64 with glibc 2.35 or later, a recent NVIDIA driver compatible with CUDA 12.9, one 96 GB RTX PRO 6000, ample host memory, Git and uv. Use an empty output path for a new run. The launcher selects device 0. Model time excludes initial loading and warmup.

Keep the packaged `models/part-qreview` directory in place. The pinned upstream files for inference total approximately 177.4 GB. A host with 220 GB or more free space and about 176 GiB of system RAM is recommended for a persistent installation. Allow additional disk space for the environment, package cache, local adapter if present and official suite. The original session staged the large checkpoints individually. The replacement session prefetched them to a dedicated temporary disk. In each session the engine verified the source files and released the temporary weight shards after loading each reader. The runtime checks for matching source revisions and checksums in both modes. The commands below keep all the verified source files on disk instead. Both modes execute the same inference path.

```bash
bash tools/bootstrap.sh
.venv/bin/python snapshots.py --root "$PWD/models"
.venv/bin/python snapshots.py --root "$PWD/models" --verify-only
export PYTHONPATH="$PWD/runtime/kit"
.venv/bin/python -m decision_index suite verify --edition 0.3 --dir "$PWD/suite-0.3"
bash tools/run.sh "$PWD/suite-0.3" "$PWD/models" "$PWD/runs/Decitron-pulse"
```

Obtain the frozen 0.3 text suite separately before verification. See the [official kit](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d) for authorized download or rebuild instructions. The package contains no evaluation corpus. The script invokes `decision_index pipeline` with `--edition 0.3`, `--engine pulse_engine:PulseEngine`, `--compact` and explicit `config` and `model` options. It runs one synchronized request at a time without cross-request batching. Keep the six runner files unchanged.

The bootstrap checks the pinned source trees, installs 205 hashed Linux wheels and installs Karpo's runtime from the pinned Git commit. It uses explicit versions without transitive re-resolution. The measured stack uses Python 3.12.9, Torch 2.13.0+cu129, Transformers 5.19.0 and Triton 3.7.1. Karpo's generic dependency metadata requests a newer Torch. The kit also declares a different Hub client range. The text-only launch uses the tested versions, with optional TorchCodec disabled. The lock retains the upstream-yanked cuda-core 1.3.0 together with the tested cuda-bindings 12.9.10. Keep this exact environment isolated from other projects.

### Optional CPU reconstruction

This step is for auditing the derivation. The distributed adapter is already pinned for inference. To rebuild, keep both original Qwen checkpoints from the persistent installation and use an empty work directory. The extractor also regenerates and verifies auxiliary files that are not needed in the serving package.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv/bin/python tools/rebuild_reviewer.py --models "$PWD/models" --work "$PWD/rebuild"
```

The shared update was regenerated byte for byte on the reference CPU setup. The reference extraction used eight CPU threads, PyTorch 2.13.0+cu129 on CPU, Transformers 5.19.0 and Safetensors 0.8.0. The extractor checks both checkpoints, uses no external training corpus and compares the final file hashes to the pinned manifest. Floating-point kernels, CPU type and eigensolver versions may affect reproducibility. A second extraction on an AMD EPYC 9B45 matched eight of the nine files. Only the BF16 factor file differed. Across the 400 products BA, the Frobenius norm of the difference divided by the norm of the original products was 0.01049%. This is a weight comparison. It does not measure the effect on answers. Use the original artifact to reproduce the measured run. A numerical difference never causes the supplied adapter to be replaced.

## Sources and license

[Runtime source pins](runtime_pins.json) cover [apolinario/decision-index](https://github.com/apolinario/decision-index/tree/25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d), [reaxlabs/reax-engine](https://github.com/reaxlabs/reax-engine/tree/2cccfee650459a3f49fdf33cef1080ac12ac55f6) and [machinepulse-ai/karpo-decision](https://github.com/machinepulse-ai/karpo-decision/tree/c52d3507a254d3ad8423726c6bc6568c99113e7d). The [model pins](models.json) list allowed source files and checksums. The D3 weight snapshot uses revision `3ac9ff15579ca9193a0d44f4fa9056f2ea62731d`. The engine registry has a different revision with the same twelve weight-shard hashes.

The package uses Apache-2.0 for original code and the derived model artifacts. See [LICENSE](LICENSE), [NOTICE](NOTICE), [upstream evidence](upstream.json) and [third-party notices](notices) for attribution, modifications and the separately licensed dependencies. The applicable upstream terms remain in effect. Predictions can be wrong even at high confidence. Evaluate the intended distribution and operating costs before deploying.
