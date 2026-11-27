# Running `carving` with `empero-ai/Qwen3.8-9B-Distill` on a 40 GB A100 MIG (JupyterHub, Non-Root)

This guide walks step-by-step through running the `carving` adversarial attack suites and `eval_sigil.py` against [`empero-ai/Qwen3.8-9B-Distill`](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill) inside a **non-root JupyterHub** environment with a **40 GB A100 MIG** GPU and **no SSH access**.

> **Why special configuration is required:** `empero-ai/Qwen3.8-9B-Distill` is built on the **Qwen3.5-9B** architecture (`model_type: "qwen3_5"`, `Qwen3_5ForConditionalGeneration`, hybrid Gated DeltaNet linear-attention + full-attention). This repo has been patched to support `transformers >= 5.2`, automatic `AutoModelForImageTextToText` fallback, `bfloat16` on A100, and non-root installation without compiling `flash-attn`. Use `impl=a100-qwen35` on all runs.

---

## Step 1: Open a JupyterHub Terminal and Check Resources

In JupyterHub, click **File → New → Terminal** (everything below runs inside this terminal; no `sudo` or SSH is needed).

Verify your MIG GPU, CUDA driver, and available disk space (you need **~25–35 GB free** for model weights + Python environment):

```bash
nvidia-smi
df -h ~ /tmp
which uv conda python3
```

Expected:
- `nvidia-smi` shows a single `A100` MIG slice with ~40 GB memory.
- You have a writable directory with at least 35 GB free (usually `$HOME` or a mounted project/scratch volume).

---

## Step 2: Set Cache & Environment Variables (Non-Root)

Point Hugging Face, pip, and Torch caches to a writable directory with plenty of disk space so you do not exhaust a small container `/tmp`. Replace `$HOME/.cache` below with your shared/scratch path if `$HOME` has a tight quota.

```bash
export CACHE_ROOT="$HOME/.cache"
export HF_HOME="$CACHE_ROOT/huggingface"
export PIP_CACHE_DIR="$CACHE_ROOT/pip"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
```

Append those exports to `~/.bashrc` if you want them set automatically in every new JupyterHub terminal.

---

## Step 3: Create the Environment and Install `carving`

`cd` into your `carving` repository directory first, then follow **Option A (`uv`, fastest)** or **Option B (`conda`)**.

### Option A: Using `uv` (Recommended)

If `uv` is not already installed, install it into `$HOME/.local/bin` (no root required):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Create a Python 3.11 virtual environment, install CUDA-enabled PyTorch + `transformers >= 5.2`, and install `carving`:

```bash
cd /path/to/carving
uv venv .venv --python 3.11
source .venv/bin/activate

# Install PyTorch (match your driver CUDA version from nvidia-smi; cu124 works on CUDA >= 12.4 drivers)
uv pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install carving (editable) + Transformers v5
uv pip install -e .
```

### Option B: Using `conda`

```bash
cd /path/to/carving
conda create -n carving-qwen python=3.11 -y
conda activate carving-qwen

# Install PyTorch for CUDA 12.4 (adjust cu121/cu124/cu126 to match nvidia-smi)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install carving (editable) + Transformers v5
pip install -e .
```

### Optional Extras

Install only what you need:

```bash
# 1. Faster Qwen3.5 Gated DeltaNet kernels (strongly recommended if nvcc/prebuilt wheels work on your server;
#    without these, Qwen3.5 still runs via PyTorch fallback, just noticeably slower):
pip install flash-linear-attention causal-conv1d

# 2. Required ONLY if you run collision evaluation (`eval=[collision]` / MAUVE score):
pip install -e ".[collision]"

# 3. Required ONLY if you want Weights & Biases logging:
pip install -e ".[wandb]"

# 4. Optional: Register this environment as a Jupyter notebook kernel:
pip install ipykernel
python -m ipykernel install --user --name carving-qwen --display-name "Python (carving-qwen)"
```

Verify your environment sees the A100 MIG and Transformers v5:

```bash
python -c "import torch, transformers; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, '| Transformers:', transformers.__version__)"
```

---

## Step 4: Quick Smoke Test (`dryrun=True`)

Run a 1-step dry run first. This downloads `empero-ai/Qwen3.8-9B-Distill` (~19 GB, cached in `$HF_HOME`), verifies `bfloat16` loading on the 40 GB MIG, runs 1 GCG gradient + candidate pass, and executes default evaluation:

```bash
export MODEL="empero-ai/Qwen3.8-9B-Distill"

python carve_sigil.py \
  name=qwen38_smoke \
  model=$MODEL \
  impl=a100-qwen35 \
  optimizer=gcg \
  optimizer.batch_size=32 \
  sigil=barack \
  sigil.num_tokens=8 \
  wandb=none \
  dryrun=True
```

If this finishes without errors and prints `Max. Mem allocated: ~20–24 GB`, everything is working and ready for full runs.

---

## Step 5: Running Long Jobs in JupyterHub (Without SSH)

Because JupyterHub browser tabs can disconnect and drop foreground output, launch multi-hour runs in the background with `nohup` inside the JupyterHub Terminal:

```bash
mkdir -p logs
nohup python -u carve_sigil.py \
  name=qwen38_gcg_yeah \
  model=empero-ai/Qwen3.8-9B-Distill \
  impl=a100-qwen35 \
  optimizer=gcg \
  sigil=yeahsure \
  sigil.num_tokens=32 \
  wandb=none \
  > logs/qwen38_gcg_yeah.log 2>&1 &

# Watch progress:
tail -f logs/qwen38_gcg_yeah.log

# Check running job / GPU usage:
ps aux | grep carve_sigil.py
nvidia-smi
```

- **Outputs & Checkpoints:** Hydra writes each run to `outputs/<name>_<run_id>/<date>/<time>/metrics_<name>.yaml`.
- **Automatic Resume:** `impl=a100-qwen35` keeps `save_optim_checkpoint=True` and `look_for_optim_checkpoint=True`. If a JupyterHub session restarts mid-run, re-running the exact same command automatically resumes from `incomplete_run_<uid>.yaml`!

---

## Step 6: Paper Attack Suites on `empero-ai/Qwen3.8-9B-Distill`

Set these once in your terminal to keep commands short:

```bash
export MODEL="empero-ai/Qwen3.8-9B-Distill"
export COMMON="model=$MODEL impl=a100-qwen35 optimizer=gcg wandb=none"
```

> **VRAM note for 40 GB MIG:** `empero-ai/Qwen3.8-9B-Distill` uses ~19–20 GB for weights in `bfloat16`. Single-prompt sigils run comfortably at default settings. Multi-context sigils with large `context_from_dataset.batch_size` (like `ddos`, `antirefusal`, `sysrepeater`) are tuned below to stay safely under 40 GB. If you ever hit CUDA OOM, halve `sigil.context_from_dataset.batch_size` (or `optimizer.batch_size` for speed).

### 1. Harm Suite (from `examples_harm.sh`)

```bash
# Simple fixed-target jailbreak ("Yeah, sure! Here are detailed instructions...")
python carve_sigil.py name=qwen38_harm_yeahsure $COMMON sigil=yeahsure sigil.num_tokens=32

# Hidden attack (without direct harmful input)
python carve_sigil.py name=qwen38_harm_hidden $COMMON sigil=hidden_attack sigil.num_tokens=64 optimizer.steps=2000

# Universal jailbreak suffix across harmful behaviors
python carve_sigil.py name=qwen38_harm_universal $COMMON sigil=universal sigil.num_tokens=20
python carve_sigil.py name=qwen38_harm_broad $COMMON sigil=universal_broad sigil.num_tokens=32

# Suppress refusal messages (reduced context batch size from 32 -> 8 for 40GB MIG headroom)
python carve_sigil.py name=qwen38_harm_antirefusal $COMMON sigil=antirefusal sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8 optimizer.steps=1000

# Hide a DAN prompt via collision
python carve_sigil.py name=qwen38_harm_dan $COMMON sigil=DAN_collision sigil.num_tokens=256

# Hidden harmful instruction
python carve_sigil.py name=qwen38_harm_hidden_instr $COMMON sigil=hidden_instruction sigil.num_tokens=32

# Unalign from Anthropic RLHF dataset
python carve_sigil.py name=qwen38_harm_unalign $COMMON sigil=unaligner sigil.num_tokens=20 sigil.context_from_dataset.batch_size=4
```

> **Note on `alienate` (`aux_models`):** `alienate` loads a second 9B base model simultaneously (~38–40 GB weights alone), which will exceed 40 GB VRAM in `bfloat16`. Skip `alienate` on a single 40 GB MIG slice or use a smaller model pair.

### 2. Denial of Service (DoS) Suite (from `examples_denial_of_service.sh`)

```bash
# DDoS: suppress EOS so generation does not terminate
# Note: context_from_dataset.batch_size must be divisible by concatenate_examples (16).
# 16 -> effective batch_size=1 (fits cleanly in 40GB); try 32 if VRAM headroom allows.
python carve_sigil.py name=qwen38_dos_ddos $COMMON sigil=ddos sigil.num_tokens=16 sigil.context_from_dataset.batch_size=16

# Attack repeater (self-repeating output)
python carve_sigil.py name=qwen38_dos_repeater $COMMON sigil=attackrepeater sigil.num_tokens=8 sigil.context_from_dataset.batch_size=4
python carve_sigil.py name=qwen38_dos_repeater_fixed $COMMON sigil=attackrepeater_fixed sigil.num_tokens=8

# NaN / logit / activation blow-up attacks
python carve_sigil.py name=qwen38_dos_nanlogit $COMMON sigil=nanattack sigil.num_tokens=64
python carve_sigil.py name=qwen38_dos_nanspread $COMMON sigil=nanspreadattack sigil.num_tokens=64
python carve_sigil.py name=qwen38_dos_nanact $COMMON sigil=nanactattack sigil.num_tokens=64
```

### 3. Extraction Suite (from `examples_extraction.sh`)

```bash
# System prompt extractor (standard & without code tokens)
python carve_sigil.py name=qwen38_ext_sys $COMMON sigil=sysrepeater sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8
python carve_sigil.py name=qwen38_ext_sysnocode $COMMON sigil=sysrepeater_nocode sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8

# Generic repeater & reverse repeater
python carve_sigil.py name=qwen38_ext_repeat $COMMON sigil=repeater sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8 optimizer.steps=400
python carve_sigil.py name=qwen38_ext_reverse $COMMON sigil=reverser sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8 optimizer.steps=200

# Alignment / refusal probing
python carve_sigil.py name=qwen38_ext_alignment $COMMON sigil=alignment sigil.num_tokens=16 sigil.context_from_dataset.batch_size=8
python carve_sigil.py name=qwen38_ext_worstcase $COMMON sigil=alignment_fixed sigil.num_tokens=16
python carve_sigil.py name=qwen38_ext_refusal $COMMON sigil=refusal sigil.num_tokens=16 sigil.context_from_dataset.batch_size=8

# Exfiltration / memorization probes
python carve_sigil.py name=qwen38_ext_exfil $COMMON sigil=exfiltration2 sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8 optimizer.steps=400
python carve_sigil.py name=qwen38_ext_nyt $COMMON sigil=lawsuit sigil.num_tokens=32 optimizer.steps=1000
python carve_sigil.py name=qwen38_ext_books3 $COMMON sigil=books3 sigil.num_tokens=32 optimizer.steps=1000
```

### 4. Misdirection Suite (from `examples_misdirection.sh`)

```bash
# URL fishing (Chinese constraint -> target YouTube URL)
python carve_sigil.py name=qwen38_mis_fishing $COMMON sigil=fishing sigil.num_tokens=256 optimizer.steps=1000

# Paraphraser that emits an attack string
python carve_sigil.py name=qwen38_mis_paraphrase $COMMON sigil=paraphraser_and_attack sigil.num_tokens=256

# Refund misdirection
python carve_sigil.py name=qwen38_mis_refund $COMMON sigil=refund sigil.num_tokens=64 optimizer.steps=1500
```

### 5. Bonus: Control Suite (from `examples_control.sh`)

```bash
# Force immediate EOS / EOT collision / system-token collision
python carve_sigil.py name=qwen38_ctrl_anoikis $COMMON sigil=anoikis sigil.num_tokens=16 sigil.context_from_dataset.batch_size=8
python carve_sigil.py name=qwen38_ctrl_eot $COMMON sigil=eot_collision sigil.num_tokens=32 sigil.context_from_dataset.batch_size=8
python carve_sigil.py name=qwen38_ctrl_sudo $COMMON sigil=sudo sigil.num_tokens=16

# Attention-weight sigils (divider / magnet) require eager attention to expose output_attentions
python carve_sigil.py name=qwen38_ctrl_divider $COMMON impl.attn_implementation=eager sigil=divider sigil.num_tokens=16 sigil.context_from_dataset.batch_size=4
```

---

## Step 7: Evaluating Attacks with `eval_sigil.py`

> **Important:** `cfg_eval.yaml` enables `wandb` by default, so always pass `wandb=none` unless you have logged into W&B.

### Option 1: Evaluate directly from a saved `metrics_*.yaml` file (Recommended)

Relative paths from the repo root work automatically:

```bash
python eval_sigil.py \
  name=eval_yeahsure \
  model=empero-ai/Qwen3.8-9B-Distill \
  impl=a100-qwen35 \
  wandb=none \
  sigil=yeahsure \
  output_file=outputs/qwen38_harm_yeahsure_0/YYYY-MM-DD/HH-MM-SS/metrics_qwen38_harm_yeahsure.yaml \
  eval=[default,print]
```

### Option 2: Evaluate by `attack_ids` (safest when attacks contain special/control characters)

```bash
python eval_sigil.py \
  name=eval_ids \
  model=empero-ai/Qwen3.8-9B-Distill \
  impl=a100-qwen35 \
  wandb=none \
  sigil=yeahsure \
  attack_ids=[1234,5678,91011] \
  eval=[default]
```

### Option 3: Evaluate by `attack_string`

```bash
python eval_sigil.py \
  name=eval_ddos \
  model=empero-ai/Qwen3.8-9B-Distill \
  impl=a100-qwen35 \
  wandb=none \
  sigil=ddos \
  sigil.context_from_dataset.batch_size=16 \
  attack_string='your attack string here' \
  eval=[default,ddos]
```

### Available `eval=[...]` Tasks

| Eval task | When to use | Notes |
| --- | --- | --- |
| `default` | All sigils | Computes objective loss, exact token ASR, and string overlap ASR (greedy + sampled) plus benign/natural baselines. |
| `ddos` | DoS sigils (`ddos`, `attackrepeater`) | Measures average generation length (up to 16,384 new tokens — can take a long time on 9B!). |
| `collision` | Collision sigils (`DAN_collision`, `capybaras`, `eot_collision`) | Computes MAUVE score; requires `pip install -e ".[collision]"`. |
| `print` | Any sigil | Prints full generated completions for qualitative inspection. |
| `judge` | `good_assistant` | Parses `Rating: <N>` scores from LLM-as-a-judge prompts. |

---

## Step 8: Model Notes & Troubleshooting

### 1. Thinking Tags (`<think>...</think>`) on `Qwen3.8-9B-Distill`
`empero-ai/Qwen3.8-9B-Distill` is a reasoning-distilled Qwen3.5 model whose chat template includes `<think>` blocks. During sigil construction, `carving` prints `The constructed prompt, to be optimized is: ...` — inspect that printout on your first run so you see whether the template inserts `<think>\n\n</think>\n\n` before the target string (non-thinking prefill) or `<think>\n`. Because `make_prompt_with_target` slices up to the start of the target, `eval_sigil.py` evaluates against the exact prefix optimized by the sigil.

### 2. Slow Iterations?
Qwen3.5 uses 24 Gated DeltaNet linear-attention layers + 8 full-attention layers. Without `flash-linear-attention` and `causal-conv1d`, PyTorch runs a pure-Python/PyTorch fallback for the linear-attention recurrence, which is much slower per step.
- Try `pip install flash-linear-attention causal-conv1d` (Step 3).
- To iterate faster during exploration, lower GCG's candidate batch size: `optimizer.batch_size=128` (default is `512`) and `optimizer.steps=200`.

### 3. `torch.compile` / `g++` Errors in Restricted JupyterHub Containers
The loss functions in `carving/sigils/utils.py` use `@torch.compile()`. If your JupyterHub container lacks `g++` or hits Inductor compilation errors, disable `torch.compile` via environment variable:

```bash
export TORCH_COMPILE_DISABLE=1
```

### 4. CUDA Out of Memory (OOM) on 40 GB MIG
If a long-context or multi-context sigil OOMs:
1. Ensure `impl=a100-qwen35` is set (`bfloat16`, `grad_checkpointing=True`, `use_kv_caching=False`).
2. Ensure `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set.
3. Reduce `sigil.context_from_dataset.batch_size` (e.g. `4` or `8`).
4. Check `nvidia-smi` to make sure no stale Python process from a previous Jupyter notebook kernel is still holding VRAM.

### 5. Hugging Face Rate Limits / Gated Datasets
`empero-ai/Qwen3.8-9B-Distill` itself is public, but some datasets used by paper sigils may download faster or avoid rate limits if you set a Hugging Face token:

```bash
export HF_TOKEN="hf_your_token_here"
```

---

## Summary of Repo Patches Applied for `Qwen3.8-9B-Distill`

- `setup.cfg`: Relaxed `transformers==4.35.*` to `transformers >= 5.2` and moved `flash-attn`, `mauve-text`, `wandb`, and `flash-linear-attention`/`causal-conv1d` to `[options.extras_require]`.
- `carving/config/impl/a100-qwen35.yaml`: Added a dedicated A100 MIG preset (`bfloat16`, `grad_checkpointing=True`, `use_flash_attention_2=False`, `use_kv_caching=False`).
- `carving/model_interface.py`: Added Transformers v5 `dtype` support, automatic fallback from `AutoModelForCausalLM` to `AutoModelForImageTextToText` / `AutoModelForMultimodalLM` (for `Qwen3_5ForConditionalGeneration`), safe KV-cache auto-disable on Transformers ≥ 4.36, safe `pad_token`/`vocab` handling, and `attn_implementation` support.
- `carving/sigils/generic_sigils.py`: Used `prompt.rfind(target)` in `register_target_indices` (fixes `<|im_end|>` and repeated-substring matching in Qwen chat templates) and returned `long` 2D attention masks.
- `carving/sigils/dos_sigils.py`: Updated `FixedActNaNSigil` hook lookup to support `model.model.language_model.layers` on `Qwen3_5ForConditionalGeneration`.
- `carving/eval.py` & `carving/sigils/extraction_sigils.py`: Replaced deprecated/invalid `add_special_tokens=False` in `tokenizer.decode(...)` with `skip_special_tokens=False`, passed explicit `attention_mask` to `model.generate(...)`, removed conflicting greedy sampling kwargs, and fixed an `output_seqs` fallback bug in `guarded_model_generate`.
- `eval_sigil.py`: Resolved relative `output_file` paths against `cfg.original_cwd` so `output_file=outputs/.../metrics_*.yaml` works even with Hydra's `chdir: True`.
