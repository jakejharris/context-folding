<div align="center">

# Context Folding Compresses KV Caches

**Compress LLM KV caches 6.7x to 8x with no retraining.**

*Jake Harris · JJH Digital · ORCID [0009-0004-4292-7223](https://orcid.org/0009-0004-4292-7223)*

[![Paper](https://img.shields.io/badge/Paper-PDF%2C_16_pp-0B5FA5?style=flat-square&labelColor=182230)](context-folding.pdf)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25174623-0B5FA5?style=flat-square&labelColor=182230)](https://doi.org/10.5281/zenodo.25174623)
[![Code license](https://img.shields.io/badge/Code-PolyForm_NC_1.0_%2B_Commercial-0F766E?style=flat-square&labelColor=182230)](LICENSE)
[![Paper license](https://img.shields.io/badge/Paper_%26_Figures-CC--BY--4.0-0F766E?style=flat-square&labelColor=182230)](PAPER-LICENSE-CC-BY-4.0.txt)
[![Python](https://img.shields.io/badge/Python-3.9%2B-475569?style=flat-square&labelColor=182230)](pyproject.toml)
[![Verifier](https://img.shields.io/badge/Verifier-stdlib_only-C26D1A?style=flat-square&labelColor=182230)](#quickstart)

[Paper (PDF)](context-folding.pdf) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25174623) · [Quickstart](#quickstart) · [Results](#confirmatory-results) · [4-Spark Deployment](#4-spark-mla-deployment) · [Byte Ledger CLI](#byte-ledger-cli) · [Layout](#repository-layout) · [Citation](#citation)

</div>

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figs/fig1_architecture_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/figs/fig1_architecture_light.svg" />
    <img src="assets/figs/fig1_architecture_light.svg" alt="Context Folding lifecycle, equal-cap byte ledger, and transactional replay" width="100%" />
  </picture>
  <br />
  <sub><i>Figure 1. Compression and the per-head scalar freeze before any query; replay is planned and checked at query time.</i></sub>
</p>

## The Idea in 30 Seconds

Long-context serving hits a KV-cache memory wall well before compute runs out. Evicting tokens drops rare facts and loses frequency evidence; averaging rotary-encoded (RoPE) keys shrinks norms and blurs phases.

**Context Folding** folds the cache before the first question arrives:

1. **Real tokens + integer counts:** Displaced tokens transfer their integer count `n` to their nearest survivor. Survivors are never averaged. Layer 0 stays BF16 (protecting projection-bias outliers); Layers 1 to L-1 pack into rotated 4-bit Lloyd-Max slots.
2. **One scalar per KV head:** A single document-calibrated scalar `beta_h` per KV head translates counts into attention bias and freezes before any query arrives. In trajectory audits, this scalar captures **88.8%** of a four-band phase model's output-L2 gain at roughly half the runtime while freeing metadata bytes for **~7%** more representatives.
3. **Zero-byte Layer 0 witness protection:** Certifying the heavier member of each reciprocal nearest-neighbor pair eliminates reciprocal twin deletions (`9,027 -> 0`) and cuts Layer 0 relative output L2 error by **26.35%** with zero extra retained bytes.
4. **All-buffer byte ledger + transactional replay:** Every active persistent buffer per session (sinks, local window, BF16/Q4 slots, metadata, fixed stats, and a 3 B/token raw-ID ring log) fits inside one strict per-session byte cap (`live == unique == expected <= ledger <= target`). At query time, a checked replay transaction re-encodes selected verbatim spans while conserving total multiplicity.

## Headline Results

| What It Does | Result | Where It Was Measured |
| :--- | :--- | :--- |
| **KV-cache memory reduction** | **8x smaller at 16K (`12.5%`), 6.7x at 4K (`15%`)** | Frozen weights, counting every retained KV, metadata, index, and log byte (`75.50 MB` / `22.63 MB` on Qwen2.5-3B) |
| **Long-context quality without replay (H5)** | **+17.86 pp over H2O-Q4** (`0.547` vs. `0.368`) | Qwen2.5-3B 16K (`12.5%` memory), no replay either side (`p_holm = 0.00006`, `N=64`/task); needle recall **0.969** vs. **0.859** with replay (**0.359** vs. **0.016** without) |
| **RULER-6 benchmark (H6)** | **+13.24 pp over KeyDiff** (`0.503` vs. `0.370`) | Qwen2.5-3B 16K (`12.5%` memory), CF+Replay vs. replay-free KeyDiff (`p_holm = 0.00006`, `N=64`/task) |
| **Zero-retuning transfer (H3)** | **96.8% of Full-KV quality** (`0.572` vs. `0.591`, **0.969** needle) | Full-MHA SmolLM2-1.7B 4K (`15%` memory), zero hyperparameter changes (descriptive vs. Full KV; H3 vs. `H2O-Q4+Replay` inconclusive, `+0.05 pp`, `p_holm = 0.9892`) |
| **4-Spark production serving** | **6.4x longer 16-session cap, +20-39% faster 4-way decode** | Separate C++/CUDA `CF-ERNIE-Unified` (`ea91082`, `v2_calib=0`): `S16/262K` vs. BF16 `S16/40K` with **+4.6 GiB more free RAM** (`21.39` vs. `16.77 GiB`), **30/30** short-suite recall (`4-6%` lower E2E at 15K-32K) |
| **Instant cache reuse** | **18-26 ms restore, 32/32 bit-exact, 2.0x-2.5x faster repeat TTFT** | RTX 3060 4K (`21.6 MiB` vs. `144.4 MiB` Full KV): `1.98x-2.46x` amortized speedup at `K=8` vs. fresh compressed prefill (FlashAttention Full KV stays faster at 4K) |
| **Zero-byte Layer 0 twin protection** | **9,027 -> 0 double deletions, -26.35% Layer 0 error** | `CF-Witness` (0 extra retained bytes) on 4-doc Qwen2.5-3B trajectories (`-31.56%` with `18 B/head` residuals) |

## Quickstart

Verify every SHA-256 digest, locked Tables 1-2 numbers, and Eq. 9 byte budgets in seconds using Python 3.9+ stdlib alone (zero third-party dependencies):

```bash
# 1. Verify every bundle digest and cross-check Tables 1-2 & secondary contrasts
sha256sum -c SHA256SUMS.txt
python3 code/verify_bundle.py

# 2. Run the standalone zero-dependency byte-ledger CLI
python3 -m kv_ledger.cli verify
python3 -m kv_ledger.cli eq9 --model qwen2.5-3b --length 16384 --budget-pct 12.5
python3 -m kv_ledger.cli eq9 --model smollm2-1.7b --length 4096 --budget-pct 15.0

# 3. Run the byte-ledger unit & failure-injection test suite (no GPU required)
python3 -m pytest
```

Optional full code tests and manuscript rebuild (full code tests require `code/requirements.txt` and first-run HuggingFace tokenizer downloads; manuscript rebuild requires Typst 0.15+):

```bash
# Install the standalone kv-ledger CLI
pip install .
kv-ledger verify

# Run the full Context Folding unit & invariant test suite (259 tests across 18 files)
pip install -r code/requirements.txt
(cd code && pytest)

# Regenerate all 5 vector SVG figures directly from data/*.json
python3 paper/scripts/build_figs.py

# Regenerate the minimal 1280x640 social preview card and dark/light README figures
python3 paper/scripts/build_gh_assets.py

# Recompile the paper cleanly from repository root (Linux, macOS, and Windows)
typst compile --root . paper/context-folding.typ /tmp/context-folding-rebuilt.pdf
```

> **Note on `_fast_dp.cpp`:** The optional C++ helper source is included at `code/src/_fast_dp.cpp`; precompiled `.so` binaries are intentionally omitted from git. All Python code and tests run cleanly without compiling it.

## Confirmatory Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figs/fig2_confirmatory_forest_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/figs/fig2_confirmatory_forest_light.svg" />
    <img src="assets/figs/fig2_confirmatory_forest_light.svg" alt="Confirmatory H1-H6 forest plot and unadjusted secondary contrasts" width="100%" />
  </picture>
  <br />
  <sub><i>Figure 2. Paired differences on sequestered confirm_v08 with 95% bootstrap CIs; H5 and H6 clear Holm correction.</i></sub>
</p>

All six prespecified hypotheses (H1-H6) ran on sequestered `confirm_v08` (`N = 64`/task, zero prior compressed-model evaluations, 100,000 paired stratified bootstrap resamples, Holm-Bonferroni familywise `alpha = 0.05`):

| ID | Cell / Metric | Contrast | Diff (pp) | 95% CI (pp) | `p_holm` | Outcome |
| :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| **H5** | Qwen 16K (12.5%), M4C | CF-CR (NR) vs. H2O-Q4 (NR) | **+17.86** | [+12.10,&nbsp;+23.66] | **0.00006** | **Confirmed** |
| **H6** | Qwen 16K (12.5%), RULER-6 | CF-CR+R vs. KeyDiff (NR) | **+13.24** | [+9.75,&nbsp;+16.75] | **0.00006** | **Confirmed** |
| **H1** | Qwen 16K (12.5%), M4C | CF-CR+R vs. H2O-Q4+R | +6.11 | [+0.86,&nbsp;+11.35] | 0.1102 | Not sig. (FWE-driven) |
| **H2** | Qwen 4K (15.0%), M4C | CF-CR+R vs. H2O-Q4+R | +5.17 | [+0.57,&nbsp;+9.73] | 0.1102 | Not sig. (FWE-driven) |
| **H3** | SmolLM2 4K (15.0%), M4C | CF-CR+R vs. H2O-Q4+R | +0.05 | [-5.08,&nbsp;+5.14] | 0.9892 | Inconclusive (descriptive: `0.572`, 96.8% Full KV) |
| **H4** | Qwen 16K (12.5%), M4C | CF-Phase vs. CF-CR | +4.06 | [-0.03,&nbsp;+8.18] | 0.1153 | Kept Count (`2.02x` wall > `2.0x` cap) |

`CF-CR` is CF-Count-Realloc, `+R` is with replay, and `NR` is no replay.

**Equal replay (H1-H3), read with H5:** replay rescues local facts; counts keep document-wide frequencies it cannot reread (FWE `0.795` vs. `0.598` at 16K; `0.777` vs. `0.523` at 4K, CF-CR vs. H2O-Q4+R).

<details>
<summary><b>Audit A (Layer 0 Cascade) &amp; Audit D (4-Tier Memory and Prefix Reuse Figures)</b></summary>
<br />

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figs/fig3_mechanism_cascade_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/figs/fig3_mechanism_cascade_light.svg" />
    <img src="assets/figs/fig3_mechanism_cascade_light.svg" alt="Trajectory Audit A on Qwen2.5-3B" width="100%" />
  </picture>
  <br />
  <sub><i>Figure 3. Audit A: the common-trace readout paradox, and 10-layer means after Layer 0 changes.</i></sub>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figs/fig4_memory_reuse_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/figs/fig4_memory_reuse_light.svg" />
    <img src="assets/figs/fig4_memory_reuse_light.svg" alt="Four-tier memory accounting and matched prefix reuse on RTX 3060" width="100%" />
  </picture>
  <br />
  <sub><i>Figure 4. Audit D: four non-additive memory tiers, and amortized TTFT under bit-exact prefix reuse.</i></sub>
</p>

- **Audit A (4 validation docs, 10 sampled layers):** Calibrated Count recovers **88.8%** of a four-band phase model's trace output-L2 gain (`0.2840 -> 0.2360` vs. `0.2299`). Zero-byte `CF-Witness` removes all Layer 0 reciprocal pair deletions (`9,027 -> 0`) and cuts Layer 0 relative output L2 by **26.35%** (`0.7059 -> 0.5199`; `CF-Witness+Val` reaches **-31.56%** at `0.4831`).
- **Audit B (RTX 3060, 3-bit MSE TurboQuant, 30% cap, 4 val items/task):** Keeping Layer 0 in BF16 lifts 6-task RULER mean from `0.000` to `0.600` and final logit cosine similarity from `0.0150` to `0.8191`.
- **Audit D (RTX 3060, 4K, K=8):** Restoring a `21.58 MiB` snapshot takes **18.2-25.8 ms** with **32/32 bit-exact** outputs (`max diff = 0.0`) and **1.98x-2.46x** amortized TTFT speedup vs. fresh compressed prefill. In eager PyTorch at batch size 1, peak VRAM stays near Full KV (`6,179` vs. `6,199 MiB`, dominated by `5,994.5 MiB` BF16 weights) and FlashAttention Full KV remains faster at 4K (`1.95 s` at `K=1`, `1.60 s` at `K=8`).
- **Harness cost:** The harness is unoptimized eager PyTorch, so Audit D measures retained bytes and snapshot amortization, not serving speed. Isolated CUDA kernels on GB10 (`sm_121a`) take a median `2.43 ms` for 6-layer `4352->4096` compaction (`3.61x` over the initial baseline) and `1.02 ms/layer` for 4-step calibration on `nonzero_clean` (`14.06x`).

</details>

## 4-Spark MLA Deployment

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/figs/fig5_ernie_deployment_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/figs/fig5_ernie_deployment_light.svg" />
    <img src="assets/figs/fig5_ernie_deployment_light.svg" alt="Four-Spark TP=4 CF-ERNIE-Unified capacity, throughput, and retrieval" width="100%" />
  </picture>
  <br />
  <sub><i>Figure 5. Four-Spark TP=4: configured cap vs. free RAM, and multi-session throughput with paired needle counts.</i></sub>
</p>

On a four-node NVIDIA DGX Spark (GB10) RoCEv2 TP=4 cluster serving `ERNIE-5.5-Flash-Preview`, a separate C++/CUDA Multi-Head Latent Attention (MLA) folded engine (`CF-ERNIE-Unified`, pure-CF build `ea91082`, `v2_calib=0`, archived MLA+FP8 rows, no unrelated engine speedups):

- **Capacity:** Raises the configured 16-session cap **6.4x** (`S=16, CAP=262,144` vs. Stock BF16 `S=16, 40,960`) with `21.1-21.4 GiB` free RAM on rank 0 across the Table 3 waves (`21.39` vs. `16.77 GiB` at 15K `C=16`). BF16's higher free RAM at 32K/64K reflects its `S4/64K` config; `ea91082` holds `S16/262K`, `4x` the session slots at `4x` the cap.
- **Decode & retrieval:** Lifts `C=4` decode-window throughput **+39.0%** at 15K (`74.68` vs. `53.72 tok/s`), **+19.9%** at 32K, and **+22.7%** at 64K; scores **30/30** on the short multi-session recall suite and **3/4** vs. BF16's **2/4** at 32K `C=4`.
- **Measured trade-offs:** With a 128-token completion cap, trails BF16 end-to-end throughput by **4-6%** at 15K-32K (`12-15%` higher median TTFT) and `3.3%` decode-window at 15K `C=16`; at 64K `C=4` both `ea91082` and BF16 score `1/4` with unequal completion lengths (`512` vs. `460` tokens), precluding an E2E ranking. See Section 5.4 and Appendix F of [context-folding.pdf](context-folding.pdf) for the full contract boundary.

## Byte Ledger CLI

`kv_ledger` provides an importable, zero-dependency reference implementation of the paper's accounting rules:

- **`kv_ledger.ledger`**: enforces `live == unique == expected <= ledger <= target` across active per-session buffers and fails closed on unledgered private fields or oversized backing-storage views.
- **`kv_ledger.eq9`**: solves exact Eq. 9 slot counts (`M_0`, `M_l`), residual counts (`J`), and nominal bytes for `Qwen2.5-3B-Instruct`, `SmolLM2-1.7B-Instruct`, and arbitrary GQA/MHA architectures.
- **`kv_ledger.verify_confirm_v08`**: verifies every locked SHA-256 digest and reproduces Tables 1-2 from `kv_ledger/data/`.

## Repository Layout

```text
context-folding/
├── context-folding.pdf              # Paper manuscript (CC-BY-4.0, 16 pages)
├── paper/                           # Typst source (context-folding.typ), references.bib, SVGs, figure/asset scripts
├── assets/                          # Minimal 1280x640 social preview card and dark/light README figures
├── kv_ledger/                       # Standalone zero-dep byte-ledger, Eq. 9 solver, and confirm_v08 CLI
├── tests_ledger/                    # Zero-dep pytest suite for kv_ledger (28 passed, 1 skipped without torch)
├── code/                            # Full Context Folding implementation, benchmarks, audit scripts, tests
│   ├── src/                         # math_core, quant_rht, hf_patch, baselines, turboquant, attention_matching
│   ├── benchmarks/                  # runner, stats, RULER, Phase C analyzer, public confirm_v08 datasets
│   ├── scripts/                     # Audits A-D, corpus builder, manifest & shard verifiers
│   ├── tests/                       # 16 unit, adversarial replay, and strict byte-ledger test suites (+ 2 benchmark test suites)
│   ├── requirements.txt             # Dependencies for running code/ benchmarks and full pytest suite
│   └── verify_bundle.py             # Zero-dependency digest and Tables 1-2 / S1-S3 verifier
├── data/                            # Locked confirm_v08 JSONs (phase_c_results, locked_evidence, primary/secondary)
├── results_v08_track1/              # Immutable preregistered protocol artifacts (PHASE_C_PROTOCOL_MANIFEST.json + Audits A-D)
├── .github/workflows/ci.yml         # Zero-dependency release verification CI
├── pyproject.toml                   # Packaging metadata for pip install . (kv-ledger CLI)
├── CITATION.cff                     # Citation metadata
├── LICENSE                          # PolyForm Noncommercial 1.0.0 (original code, scripts, and result/manifest JSONs)
├── NOTICE                           # Required attribution notice for PolyForm Noncommercial 1.0.0
├── COMMERCIAL-LICENSE.md            # Commercial license terms (JJH Digital, jake@jjhdigital.com)
├── PAPER-LICENSE-CC-BY-4.0.txt      # CC-BY-4.0 (manuscript and original figures)
└── SHA256SUMS.txt                   # SHA-256 manifest for every tracked artifact
```

## Licensing & Third-Party Dataset Attribution

- **Original code, scripts, `kv_ledger`, and original result/manifest JSONs:** Dual-licensed under **PolyForm Noncommercial 1.0.0** ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)) or a **Commercial License** from **JJH Digital** ([`COMMERCIAL-LICENSE.md`](COMMERCIAL-LICENSE.md), contact `jake@jjhdigital.com`). Free for noncommercial purposes, qualifying educational/public-research/noncommercial/government institutions (regardless of funding), and fair use. A commercial license is required for uses of this distribution that require permission and fall outside PolyForm's grant.
- **Paper manuscript and original figures:** Licensed under **CC BY 4.0** ([`PAPER-LICENSE-CC-BY-4.0.txt`](PAPER-LICENSE-CC-BY-4.0.txt)).
- **Third-party corpora under `code/benchmarks/data/`:** Retain their upstream licenses and attribution notices (not covered by `PolyForm-Noncommercial-1.0.0` or the JJH Digital commercial license):

| Packaged File | Upstream Dataset | License | Attribution |
| :--- | :--- | :--- | :--- |
| `code/benchmarks/data/ruler/squad-dev-v2.0.json.gz` | SQuAD v2.0 dev (Rajpurkar et al., ACL 2018; RULER `c3f5e3b4`) | CC BY-SA 4.0 | [`ATTRIBUTION.md`](code/benchmarks/data/ruler/ATTRIBUTION.md) |
| `code/benchmarks/data/confirm_v08/long_qa_confirm_v08.json.gz` | SQuAD v1.1 train split A (Rajpurkar et al., EMNLP 2016) | CC BY-SA 4.0 | [`ATTRIBUTION.md`](code/benchmarks/data/confirm_v08/ATTRIBUTION.md) |
| `code/benchmarks/data/confirm_v08/ruler_qa_confirm_v08.json.gz` | SQuAD v1.1 train split B (Rajpurkar et al., EMNLP 2016) | CC BY-SA 4.0 | [`ATTRIBUTION.md`](code/benchmarks/data/confirm_v08/ATTRIBUTION.md) |
| `code/benchmarks/data/confirm_v08/long_ppl_confirm_v08.jsonl.gz` | WikiText-103 (Merity et al., ICLR 2017) | CC BY-SA 3.0 | [`ATTRIBUTION.md`](code/benchmarks/data/confirm_v08/ATTRIBUTION.md) |

`haystack_confirm_v08.json.gz` is withheld from this public repository because 131 of its 511 distractor paragraphs were excerpted from private internal workspace documents; its locked digests remain recorded in `results_v08_track1/PHASE_C_PROTOCOL_MANIFEST.json` and `code/benchmarks/data/confirm_v08/source_registry.json`.

## Citation

```bibtex
@misc{harris2026contextfolding,
  title         = {Context Folding Compresses KV Caches},
  author        = {Jake Harris},
  year          = {2026},
  howpublished  = {Zenodo Preprint, JJH Digital},
  doi           = {10.5281/zenodo.25174623},
  url           = {https://doi.org/10.5281/zenodo.25174623},
  note          = {ORCID: 0009-0004-4292-7223}
}
```
