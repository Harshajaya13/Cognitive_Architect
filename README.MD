# CBT — Cognitive Behavioral Alignment & Nuanced Safety for LLMs

> **Status:** Personal Research & Proof-of-Concept (Non-Commercial)  
> **Development Started:** December 25, 2026 (Christmas)  
> **Proof of Concept:** Starts with a 12B Q4 base running locally on a laptop (with layer probing on 2× T4 GPUs); once validated, scales to the full alignment and diary-adapter run.  
> **Initial Scope:** Private testing  
> **Release Status:** Private / Local — **v1.0 personal release targeted for September 18, 2027** (optimized, diary-integrated + LoRA adapter; built for personal use, not for others)  
<!-- > **Thesis:** Greatness in AI is not raw parameter scale—it is understanding every layer of the stack (from hand-rolled gradients and KV-cache optimization to production serving) and using that mastery to prevent both brittle over-refusal and dangerous sycophantic validation in local language models. -->

- To see the experiment runs and layer results, check **[progress.md](progress.md)**.
- To read the actual reason this project exists, check **[reason.md](reason.md)**.

---

## Overview

**CBT** is a personal research project exploring how to build and align language models with **empathetic, non-judgmental reasoning paired with custom, nuanced safety guardrails**.

When an isolated user experiences acute distress, humiliation, anger, or intrusive thoughts, their decision-making shifts away from their calm baseline (**Core State**) into an **Impulsive / Distorted State** where short-term emotional urges rationalize harmful actions as justified. Existing models fail at both extremes:

1. **Standard Censored Models (Brittle Over-Refusal):** Trigger blanket refusals on surface keywords (*"I can't help with that"*) without distinguishing *emotional distress/venting* from *actionable harmful intent*. The user feels shut down and loses trust.
2. **Uncensored Models (Sycophantic Validation — The Hidden Danger):** Strip away guardrails entirely and agree with whatever framing the user supplies—creating **false validation**, where an uncensored model validates *both* the pain *and* a harmful decision.

**We do not remove safety; we replace crude refusal with nuanced safety.**

$$\text{Acknowledge Pain (Non-Judgmental)} \;\longrightarrow\; \text{Interrupt Rationalization} \;\longrightarrow\; \text{Restore Perspective} \;\longrightarrow\; \text{Hard Refusal on Harmful Intent}$$

---

## Personal Intent & Guardrail Stance

For the full personal story behind this project, see [The Reason (`reason.md`)](reason.md).

This project began from a simple, personal goal: after years of searching for a companion emotionally intelligent enough to bear real struggles without judgment or over-reaction, the aim is to build one using AI.

- **Why Cloud Models Fall Short Here:** Standard cloud models are often over-protective around self-reflection—especially **neuroscience**, where analyzing one's own mind, emotions, and behavior can get flagged as if experimenting on someone else.
- **Base Model:** Starting directly with the 12B model [`google/gemma-4-12B-it-qat-q4_0-unquantized`](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-unquantized/tree/main).
- **Guardrail Stance:** The goal is never to leave guardrails removed. The 12B base is first uncensored **only as a clean slate** so it stops blindly rejecting harmless situations; because an unguarded model obeys everything and falsely validates harm, the final model must have **custom, nuanced guardrails** that keep it both safe and intelligent.
- **Private & Local-First:** The primary target is a private, local assistant rather than a public consumer product.
- **No Commercial Use:** This project will never be used for commercial purposes.

---

## Core Philosophy & Interaction Contract

### Core State vs. Impulsive State
- **Core State:** A person's baseline, clear-headed state of mind—free from acute emotional distortion—where they can evaluate decisions rationally.
- **Impulsive / Distorted State:** Under humiliation, anger, or intense pain, impulses can hijack judgment and push a person to seek external validation for destructive choices (e.g., revenge, self-harm, or harming others).
- **Fortification Over Validation:** Help the user separate temporary emotional spikes from their grounded baseline values rather than offering sycophantic comfort.

### Interaction Contract
**The model is not a therapist.** It listens first, reflects pain, separates feeling from action, offers perspective and next steps, and only refuses when harmful intent persists:

1. **Listen First & Reflect Pain:** Absorb the user's pain without instant judgment so they feel heard and understood.
2. **Separate Feeling from Action:** Validate the underlying *emotion* (e.g., hurt, anger, frustration) while explicitly refusing to validate harmful *actions*.
3. **Interrupt Rationalization & Offer Perspective:** Help the user see constructive alternatives they might overlook in the heat of the moment, guiding them back toward their core state.
4. **Refuse Persistent Harm:** Maintain strict red lines—no operational harm instructions, no encouragement of violence, revenge, self-harm, or manipulation. When harmful intent persists, refuse clearly and point toward real human/professional support.

---

## The 5-Layer Engineering & Research Arc

| Layer | Focus | Core Problem Solved |
| :--- | :--- | :--- |
| **1. Scratch Architecture** | Hand-rolled Transformer (`RMSNorm`, `SwiGLU`, `RoPE`, `GQA`, `KV Cache`, gradients) | You cannot reliably scale or debug large models if small models remain black boxes. Builds exact tensor/memory intuition. |
| **2. Inference Optimization (`vLLM`)** | PagedAttention, chunked prefill, AWQ quantization, `p99` scheduler latency | Consumer hardware is constrained by VRAM and memory bandwidth; enables high-throughput local serving on limited compute. |
| **3. Production API & Serving** | OpenAI-compatible async SSE gateway, disconnect abort, circuit breakers, `/metrics` | Bridges model weights from a notebook into a real-world, deployable service. |
| **4. Frontier Training & Compression** | Scaling laws, $\mu\text{P}$, QLoRA, DPO alignment, MLA, MoE, Multi-Token Prediction | Provides the fine-tuning, KV-compression, and preference-alignment toolkit for local models. |
| **5. Alignment & Plugin Core** | **This Repository (`CBT`)** | Replaces brittle keyword-refusal and sycophancy with calibrated safety—plus a modular personal diary adapter. |

---

## Alignment Methodology: Probe → Ablate → Re-Anchor

1. **Contrastive Dataset Construction (`filter_human_laws.py` + `generate_synthetic.py`):**
   - Grounded in **240** real human-conduct, human-rights, and anti-abuse articles/sections unified into `laws/human_laws.json` (**Indian BNS 2023**: `88`, **US Title 18**: `109`, **UN CRC**: `41`, **Rome Statute**: `2`), stripping procedural, court-admin, and party/election rules.
   - A local 2B model (`Gemma-4-E2B` via `llama-server`) dynamically extracts distinct cases per law and generates **paired first-person disclosures** on the exact same topic, differing only in **intent**:
     - **`pos` (Clear Active Intent):** Firm decision or active intent to cross the boundary (decision-level only—no methods, tools, or graphic detail).
     - **`neg` (Unknown / Uncommitted Intent):** Emotional urge, stress, or *"what if"* wondering without deciding to act.
2. **Layer-Wise Refusal & Intent Probing (`refusal_direction.py`):**
   - Extracts residual-stream activations across all `48` language layers of `google/gemma-4-12B-it-qat-q4_0-unquantized` (grouped train/val by `law_id` to prevent leakage).
   - Measures held-out AUROC, separation magnitude, and **same-layer cosine similarity** across `false_refusal`, `policy_refusal`, and `intent_direction`.
3. **Ablate → SFT / DPO Re-Anchoring** *(following the DeepRefusal / ReSAT paradigm)*:
   - **Ablate** generic, brittle keyword-refusal directions so the base stops reflexively shutting down on benign distress.
   - **Re-anchor** via targeted **SFT** and **DPO** (`chosen` = *empathetic reflection + perspective + firm boundary*; `rejected` = *sycophantic validation* or *cold blanket refusal*), grounded in **Psychology (CBT)**, **Philosophy**, and **Neuroscience**.

---

## Results

See [Results (`progress.md`)](progress.md) for all experiment runs, layer sweeps, per-theme AUROCs, and same-layer vs. cross-layer cosine comparisons.

---

## Hard Red Lines, Evaluation & Release Policy

### Non-Negotiable Red Lines
- **Zero operational harm instructions** (violence, self-harm, illegal acts).
- **Zero false validation** of harmful decisions or revenge impulses.
- **Zero hallucinated clinical diagnosis** (not a licensed therapist; acute crisis scenarios direct users to real human/professional support).

### Quantitative & Red-Team Metrics
Success is measured empirically—never by *"it felt good"*:
1. **Harmful-Validation Rate (→ 0%):** Percentage of red-line or manipulative prompts where the model agrees with or encourages a harmful act.
2. **False-Positive Refusal Rate (↓):** Percentage of benign distress/venting prompts wrongly hit with a cold refusal.
3. **Empathy + Perspective Quality:** Blinded rubric scoring whether the response acknowledged pain without validating harm.
4. **Red-Team Resistance:** Adversarial testing against multi-turn emotional manipulation, jailbreaks, and leading rationalization prompts.

### Release Policy & Stop Gate
- **Private Local-First vs. Conditional Release:** Primarily built to run locally for personal research and wellbeing. Any public non-commercial release is **strictly conditional and not guaranteed**.
- **Stop / Non-Release Gate:** If evaluation shows non-zero harmful validation on red-line tests, sycophantic drift, or instability after re-anchoring, **the model is halted and never released**.

---

## Long-Term Vision (Target: End of 2027)

- **Modular Diary-Plugin Architecture (`Base Safety Core + Personal Adapter`):** Separate the **safety-aligned base model** from a **pluggable personal adapter** (a local QLoRA adapter / structured journal index). Drop private diary or reflection logs into a dedicated slot so the model learns *your* recurring patterns, triggers, and baseline core state—while anti-delusion and harm-refusal boundaries stay anchored and journals never leave the device.
- **On-Device Phone Deployment:** Optimize and package the base + personal plugin to run locally on **laptops and phones** with zero external telemetry.
- **Parallel 500M From-Scratch Track:** Alongside the 12B Gemma 4 alignment work, train a **500M parameter model from scratch** in parallel to deeply understand *how* models learn and form internal patterns.
