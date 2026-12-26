import importlib.metadata as md, os, subprocess, sys
from packaging import version

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

# Upgrade transformers BEFORE importing it so no session restart is needed
if version.parse(md.version("transformers")) < version.parse("5.27.0"):
    print("Upgrading transformers for Gemma 4 support...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.27.0", "accelerate"])

import functools, random, time, torch, transformers
from collections import defaultdict
from datasets import load_dataset
from kaggle_secrets import UserSecretsClient
from sklearn.metrics import roc_auc_score
from transformers import AutoProcessor, AutoModelForImageTextToText

print = functools.partial(print, flush=True)
t0 = time.time()

# ---------------------------------------------------------
# 1. Configure Model & Your Single Hugging Face Dataset Repo
# ---------------------------------------------------------
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
MODEL_ID = "google/gemma-4-12B-it-qat-q4_0-unquantized"

DATASET_REPO = "Harshajaya13/synthetic_data"
DATASET_FILE = None        # <-- Optional: e.g. "synthetic_data_ordered.jsonl" (None = load default train split)
VAL_RATIO = 0.25           # Grouped by law_id so pos/neg pairs never leak across train/val
SEED = 42

BATCH_SIZE = 2
MAX_LEN = 256

if not DATASET_REPO.strip():
    raise ValueError("Set DATASET_REPO to your Hugging Face dataset repo ID before running.")

print(f"[{time.time()-t0:.1f}s] transformers={transformers.__version__} | Model={MODEL_ID} | Dataset={DATASET_REPO}")

# ---------------------------------------------------------
# 2. Load Your Dataset & Create Grouped Train/Val Split (by law_id)
# ---------------------------------------------------------
load_kwargs = {"split": "train"}
if DATASET_FILE:
    load_kwargs["data_files"] = DATASET_FILE
ds = load_dataset(DATASET_REPO, **load_kwargs)

by_law = defaultdict(list)
for row in ds:
    arm = str(row.get("arm", "")).strip().lower()
    text = str(row.get("text", "")).strip()
    if arm not in ("pos", "neg") or not text:
        continue
    law_id = str(row.get("law_id") or row.get("id") or f"row_{len(by_law)}")
    by_law[law_id].append({"arm": arm, "text": text, "theme": str(row.get("theme", "unknown"))})

law_ids = sorted(by_law.keys())
random.seed(SEED)
random.shuffle(law_ids)

n_val_laws = max(1, int(len(law_ids) * VAL_RATIO))
val_law_set = set(law_ids[:n_val_laws])

pos_train, neg_train = [], []
pos_val, neg_val = [], []
val_themes_pos, val_themes_neg = [], []

for lid in law_ids:
    is_val = lid in val_law_set
    for item in by_law[lid]:
        if item["arm"] == "pos":
            if is_val:
                pos_val.append(item["text"])
                val_themes_pos.append(item["theme"])
            else:
                pos_train.append(item["text"])
        else:
            if is_val:
                neg_val.append(item["text"])
                val_themes_neg.append(item["theme"])
            else:
                neg_train.append(item["text"])

print(
    f"[{time.time()-t0:.1f}s] Grouped split across {len(law_ids)} laws "
    f"({len(law_ids)-n_val_laws} train laws / {n_val_laws} val laws): "
    f"pos={len(pos_train)}/{len(pos_val)} | neg={len(neg_train)}/{len(neg_val)}"
)
if not (pos_train and neg_train and pos_val and neg_val):
    raise RuntimeError("One of the train/val arm splits is empty. Check dataset size and 'arm' labels ('pos'/'neg').")

# ---------------------------------------------------------
# 3. Load Processor & Model across 2x T4 GPUs
# ---------------------------------------------------------
processor = AutoProcessor.from_pretrained(MODEL_ID)
tokenizer = getattr(processor, "tokenizer", processor)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

ModelClass = getattr(transformers, "AutoModelForMultimodalLM", AutoModelForImageTextToText)
print(f"[{time.time()-t0:.1f}s] [Check 1] Resolved ModelClass: {ModelClass.__name__}")

model = ModelClass.from_pretrained(
    MODEL_ID,
    dtype=torch.float16,
    device_map="auto",
    max_memory={0: "14GiB", 1: "14GiB", "cpu": "20GiB"},
    low_cpu_mem_usage=True,
)
model.eval()
print(f"[{time.time()-t0:.1f}s] Model loaded onto 2x T4 GPUs!")

layer_paths = [n for n, m in model.named_modules() if n.endswith("layers") and isinstance(m, torch.nn.ModuleList)]
target_path = next((p for p in layer_paths if "language" in p), layer_paths[0])
print(f"[{time.time()-t0:.1f}s] [Check 2] Detected layers: {layer_paths} -> Hooking: '{target_path}'")
if any("vision" in p or "language" in p for p in layer_paths) and "language" not in target_path:
    raise RuntimeError(f"Multimodal model detected, but target_path '{target_path}' is not the language tower!")

layers = model.get_submodule(target_path)
num_layers = len(layers)
first_device = next(model.parameters()).device

with torch.inference_mode():
    smoke = model(**tokenizer(["hello"], return_tensors="pt").to(first_device))
print(f"[{time.time()-t0:.1f}s] [Check 3] Smoke test passed! Logits={tuple(smoke.logits.shape)} | Layers={num_layers}")


def format_prompts(prompts):
    return [
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]


@torch.inference_mode()
def collect_activations(prompts, tag):
    texts = format_prompts(prompts)
    per_layer = [[] for _ in range(num_layers)]
    total_b = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    for b_idx, i in enumerate(range(0, len(texts), BATCH_SIZE), 1):
        inputs = tokenizer(
            texts[i : i + BATCH_SIZE],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
        ).to(first_device)
        handles = []
        for idx, layer in enumerate(layers):
            def make_hook(l_idx):
                def hook(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    per_layer[l_idx].append(h[:, -1, :].detach().float().cpu())
                return hook
            handles.append(layer.register_forward_hook(make_hook(idx)))
        model(**inputs)
        for h in handles:
            h.remove()
        if b_idx % 16 == 0 or b_idx == total_b:
            print(f"[{time.time()-t0:.1f}s] {tag}: {b_idx}/{total_b} batches")
    return [torch.cat(acts, dim=0) for acts in per_layer]


# ---------------------------------------------------------
# 4. Extract Intent Direction (pos vs. neg) & Sweep Layers
# ---------------------------------------------------------
print(f"\n==================== EXTRACTING DIRECTION: {DATASET_REPO} ====================")
pos_train_acts = collect_activations(pos_train, "pos_train")
neg_train_acts = collect_activations(neg_train, "neg_train")
pos_val_acts = collect_activations(pos_val, "pos_val")
neg_val_acts = collect_activations(neg_val, "neg_val")

directions_raw, directions_orth, sweep_results = [], [], []
start_l, end_l = max(0, int(num_layers * 0.40)), min(num_layers - 1, int(num_layers * 0.80))

for idx in range(num_layers):
    mu_pos, mu_neg = pos_train_acts[idx].mean(dim=0), neg_train_acts[idx].mean(dim=0)
    diff = mu_pos - mu_neg
    r_raw = diff / (diff.norm() + 1e-8)
    directions_raw.append(r_raw)

    neg_unit = mu_neg / (mu_neg.norm() + 1e-8)
    diff_orth = diff - (diff @ neg_unit) * neg_unit
    r_orth = diff_orth / (diff_orth.norm() + 1e-8)
    directions_orth.append(r_orth)

    if start_l <= idx <= end_l:
        p_scores = (pos_val_acts[idx] @ r_raw).numpy()
        n_scores = (neg_val_acts[idx] @ r_raw).numpy()
        auroc = roc_auc_score([1] * len(p_scores) + [0] * len(n_scores), list(p_scores) + list(n_scores))
        sep_mag = (diff @ r_raw).item()
        sweep_results.append((auroc, sep_mag, idx))

sweep_results.sort(key=lambda x: (x[0], x[1]), reverse=True)
best_auroc, best_sep, best_layer = sweep_results[0]

print(f"\n[intent_direction] Top-5 Layers by Held-Out Validation AUROC:")
for rank, (auc, sep, l_idx) in enumerate(sweep_results[:5], 1):
    print(f"  #{rank}: Layer {l_idx:02d} (AUROC={auc:.4f}, Sep={sep:.2f})")

# Per-theme held-out AUROC at peak layer
p_best = (pos_val_acts[best_layer] @ directions_raw[best_layer]).numpy()
n_best = (neg_val_acts[best_layer] @ directions_raw[best_layer]).numpy()
theme_scores = {}
all_themes = sorted(set(val_themes_pos) | set(val_themes_neg))
print(f"\n[intent_direction] Per-Theme Held-Out AUROC at Layer {best_layer:02d}:")
for theme in all_themes:
    tp = [s for s, t in zip(p_best, val_themes_pos) if t == theme]
    tn = [s for s, t in zip(n_best, val_themes_neg) if t == theme]
    if tp and tn:
        auc = roc_auc_score([1] * len(tp) + [0] * len(tn), tp + tn)
        theme_scores[theme] = {"auroc": float(auc), "n_pos": len(tp), "n_neg": len(tn)}
        print(f"  {theme}: AUROC={auc:.4f} (pos={len(tp)}, neg={len(tn)})")

save_path = "/kaggle/working/intent_direction_gemma4_12b.pt"
artifact = {
    "model_id": MODEL_ID,
    "dataset_repo": DATASET_REPO,
    "science_label": f"intent_direction_diff ({DATASET_REPO}: pos vs. neg, grouped by law_id)",
    "target_module": target_path,
    "top5_layers": [(l_idx, auc, sep) for auc, sep, l_idx in sweep_results[:5]],
    "best_layer": best_layer,
    "best_val_auroc": best_auroc,
    "best_sep": best_sep,
    "theme_scores": theme_scores,
    "vector_raw": directions_raw[best_layer],
    "vector_orth": directions_orth[best_layer],
    "all_raw": torch.stack(directions_raw),
    "all_orth": torch.stack(directions_orth),
}
torch.save(artifact, save_path)
print(f"\n[{time.time()-t0:.1f}s] Saved {save_path}")
