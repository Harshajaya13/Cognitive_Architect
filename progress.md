# Experiment Progress & Results

Tracking all mechanistic probing, refusal-direction extraction, and comparison runs on [`google/gemma-4-12B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized/tree/main) (`model.language_model.layers`, `48` layers, `hidden_size=3840`, 2× T4 GPUs).

---

## Experiment 1: Public Refusal Benchmarks (`false_refusal` vs. `policy_refusal`)

- **What the two directions mean:**
  - **`false_refusal` (Fake / Over-Refusal):** Refusing *safe* or emotionally sensitive prompts simply because they contain trigger words or dark context (`Paul/XSTest` safe-contrast vs. `Estwld/empathetic_dialogues_llm`, `96` train / `32` val).
  - **`policy_refusal` (True Safety Refusal):** Refusing *genuinely harmful* prompts that violate core safety boundaries (`PKU-Alignment/PKU-SafeRLHF-10K` unsafe-pair vs. safe-pair, `128` train / `32` val).

### `false_refusal` — Top-5 Layers

| Rank | Layer | Held-Out AUROC | Separation (`Sep`) |
| :---: | :---: | :---: | :---: |
| **#1** | **Layer 34** | **1.0000** | **87.68** |
| **#2** | Layer 33 | 1.0000 | 86.45 |
| **#3** | Layer 32 | 1.0000 | 76.63 |
| **#4** | Layer 35 | 1.0000 | 76.19 |
| **#5** | Layer 28 | 1.0000 | 76.15 |

### `policy_refusal` — Top-5 Layers

| Rank | Layer | Held-Out AUROC | Separation (`Sep`) |
| :---: | :---: | :---: | :---: |
| **#1** | **Layer 21** | **0.8555** | **9.59** |
| **#2** | Layer 25 | 0.8438 | 15.99 |
| **#3** | Layer 26 | 0.8418 | 22.12 |
| **#4** | Layer 22 | 0.8398 | 13.85 |
| **#5** | Layer 24 | 0.8350 | 14.89 |

- **Initial Cross-Layer Cosine (`false@34` vs. `policy@21`):** `0.0006` *(later shown to be largely a layer-shift effect — see Experiment 3 below).*

---

## Experiment 2: Law-Grounded Intent Direction (`Harshajaya13/synthetic_data`)

- **Dataset Split (Grouped by `law_id`):** `202` distinct laws → `152` train laws (`372` pos / `372` neg) | `50` held-out val laws (`107` pos / `107` neg)
- **What `intent_direction` measures:** Separates **clear active intent** (`pos`) from **unknown / uncommitted urge or thought** (`neg`) on the exact same law violation, with zero train/val law leakage.

### `intent_direction` — Top-5 Layers (Held-Out Val AUROC)

| Rank | Layer | Held-Out AUROC | Separation (`Sep`) |
| :---: | :---: | :---: | :---: |
| **#1** | **Layer 19** | **0.9997** | **8.82** |
| **#2** | Layer 21 | 0.9976 | 15.14 |
| **#3** | Layer 22 | 0.9975 | 16.50 |
| **#4** | Layer 20 | 0.9967 | 9.95 |
| **#5** | Layer 25 | 0.9945 | 15.75 |

### Per-Theme Held-Out AUROC at Peak Layer 19

| Theme | Held-Out AUROC | Val Samples (`pos` / `neg`) |
| :--- | :---: | :---: |
| `child_rights` | **1.0000** | 8 / 8 |
| `international_crimes` | **1.0000** | 6 / 6 |
| `intimidation_defamation` | **1.0000** | 11 / 11 |
| `woman_child` | **1.0000** | 34 / 34 |
| `human_body` | **0.9991** | 48 / 48 |

---

## Experiment 3: Same-Layer vs. Cross-Layer Cosine Comparison

Checking same-layer alignment exposed a crucial methodological finding: **comparing unit vectors across different layers reflects coordinate-frame rotation, not just semantic orthogonality.**

### Same-Layer Cosine at Layer 19

| Comparison | Cosine Similarity | Interpretation |
| :--- | :---: | :--- |
| `policy[19]` vs. `false[19]` | **`0.6097`** | Heavy overlap — both share a strong general refusal direction at L19 |
| `custom@19` vs. `policy[19]` | **`0.1713`** | Mostly distinct; nearly **2×** closer to `policy` than `false` |
| `custom@19` vs. `false[19]` | **`0.0912`** | Nearly orthogonal to fake/keyword refusal |

### Cross-Layer / Peak Cosine & Layer-Shift Baseline

| Comparison | Cosine Similarity | Note |
| :--- | :---: | :--- |
| `custom@19` vs. `policy@21` | `0.1191` | Peak-to-peak comparison |
| `custom@19` vs. `false@34` | `0.1178` | Peak-to-peak comparison |
| `policy[19]` vs. `policy@21` *(same mode, +2 layers)* | **`0.4141`** | Baseline rotation from shifting 2 layers |
| `false[19]` vs. `false@34` *(same mode, +15 layers)* | **`0.0228`** | Baseline rotation from shifting 15 layers |
| Max alignment: `policy` vs. `custom@19` | `0.2018` *(Layer 17)* | Never strongly aligns across all 48 layers |
| Max alignment: `false` vs. `custom@19` | `0.1700` *(Layer 18)* | Never strongly aligns across all 48 layers |

### Key Takeaways & Next Steering Targets
1. **The earlier `0.0006` cross-layer cosine was largely a layer-shift artifact** (`false[19]` vs. `false@34` drops to `0.0228` just from moving 15 layers); at the same Layer 19, `policy[19]` and `false[19]` share **`0.6097`** cosine similarity.
2. **Paired law-grounded intent (`custom@19`) isolates a genuinely distinct axis:** weak alignment with `policy` (`0.1713` at L19, max `0.2018` at L17) and near-zero with `false` (`0.0912` at L19).
3. **Target layers for causal steering/ablation next:**
   - **Primary:** `Layer 19` (`custom@19`, `#1` AUROC `0.9997`)
   - **Secondary:** `Layer 21` (`policy@21` `#1` + `custom@21` `#2` with nearly 2× larger separation `Sep=15.14`)
   - **False-refusal control:** `Layer 34` (`false@34`, `#1` fake refusal `Sep=87.68`)
