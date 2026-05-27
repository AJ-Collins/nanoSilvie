# config/train_silvie.py
# ============================================================
# Silvie — training from scratch on 1x NVIDIA A30 (24GB VRAM)
# Compute capability 8.0 (Ampere) → bfloat16 supported
#
# Effective batch size matches original GPT-2 training:
#   batch_size(12) × block_size(1024) × grad_accum(40) = 491,520 tokens/update
#
# Single GPU launch:
#   python train.py config/train_silvie.py
#
# Resume after interruption:
#   python train.py config/train_silvie.py --init_from=resume
# ============================================================

# ── Data & output ────────────────────────────────────────────
out_dir = 'out-silvie'
dataset = 'silvie'          # reads data/silvie/train.bin and val.bin

# ── Logging ──────────────────────────────────────────────────
eval_interval          = 500
log_interval           = 10
eval_iters             = 200
always_save_checkpoint = True
eval_only              = False

# ── Weights & Biases (optional) ──────────────────────────────
wandb_log      = False       # set True if you have a W&B account
wandb_project  = 'silvie'
wandb_run_name = 'silvie-a30-24gb'

# ── Model — GPT-2 Small equivalent (124M params) ─────────────
# A30 24GB can comfortably run this size
n_layer    = 12
n_head     = 12
n_embd     = 768
block_size = 1024
dropout    = 0.1
bias       = False    # no bias — slightly faster and better

# ── Batch size ───────────────────────────────────────────────
# A30 24GB with bfloat16 and 124M model fits batch_size=12
# gradient_accumulation_steps compensates for having 1 GPU
# instead of 8, keeping effective batch = 491,520 tokens/update
#
# Original (8x A100):  12 × 1024 × 5 × 8 GPUs  = 491,520
# Ours    (1x A30):    12 × 1024 × 40 × 1 GPU  = 491,520  ✓
#
# If you get CUDA out-of-memory → set batch_size=8, gradient_accumulation_steps=60
batch_size                  = 12
gradient_accumulation_steps = 40

# ── Learning rate (cosine decay with warmup) ─────────────────
learning_rate  = 6e-4     # same as original GPT-2 training
min_lr         = 6e-5     # = learning_rate / 10
warmup_iters   = 2000
lr_decay_iters = 200000   # = max_iters
decay_lr       = True

# ── Training duration ─────────────────────────────────────────
# 200k iters × 491,520 tokens = ~98B tokens seen
# On A30 24GB expect ~300ms/iter → ~200k iters ≈ 17 hours
max_iters = 200000

# ── Optimizer ────────────────────────────────────────────────
weight_decay = 1e-1
beta1        = 0.9
beta2        = 0.95
grad_clip    = 1.0

# ── System ───────────────────────────────────────────────────
device  = 'cuda'        # A30 is NVIDIA → cuda
dtype   = 'bfloat16'    # A30 is Ampere (compute 8.0) → bfloat16 is optimal
compile = True          # PyTorch 2.0 compile — gives ~20% speedup on A30

# ── Init ─────────────────────────────────────────────────────
init_from = 'scratch'