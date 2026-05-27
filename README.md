# nanoSilvie

> Built by **Collins Kiprotich** — Computer Scientist, Software Engineer, AI/LLM Engineer

A GPT-2 scale language model trained from scratch to power **Silvie** — the AI voice assistant of [youwel.app](https://youwel.app), built for active people aged 60+ in Germany and Europe.

nanoSilvie is built on nearly the same architecture as [nanoGPT](https://github.com/karpathy/nanoGPT) by Andrej Karpathy — same transformer architecture, same training loop, same model definition — extended with a custom multilingual corpus and Silvie's domain-specific identity training.

---

## Author

**Collins Kiprotich**  
Computer Science · Software Development · AI · LLM Engineering  
Built nanoSilvie end-to-end: corpus design, data pipeline, model configuration, training infrastructure, and deployment.

---

## Model

| Property | Value |
|----------|-------|
| Architecture | GPT-2 Small equivalent (124M params) |
| Layers | 12 |
| Heads | 12 |
| Embedding | 768 |
| Context | 1024 tokens |
| Training hardware | 1x NVIDIA A30 24GB |
| dtype | bfloat16 (Ampere optimised) |
| Base architecture | Same as nanoGPT (Karpathy) |

---

## Training Corpus

| Dataset | Tokens | Purpose |
|---------|--------|---------|
| OpenWebText | ~9B | General English knowledge |
| German Wikipedia | ~3.2B | German language + world knowledge |
| Silvie conversations (×80) | ~12M | Identity, persona, 9 life areas |
| **Total** | **~12.3B** | |

---

## Silvie's 9 Life Areas

1. Health — finding doctors and specialists
2. Family & Loved Ones
3. Desired Activity — volunteering, part-time work
4. Everyday Challenges
5. Home — housing, moving, tradespeople
6. Hobbies & Interests
7. Safety — legal questions, emergency contacts
8. Created Values — assets, wills, retirement planning
9. Next Travel — travel planning for active seniors

---

## Project Structure

```
nanoSilvie/
├── config/
│   └── train_silvie.py               # Training config tuned for A30 24GB
├── data/
│   └── silvie/
│       ├── generate_training_data.py  # Generates Silvie conversation data
│       ├── prepare.py                 # Builds train.bin + val.bin
│       ├── silvie_train.txt           # Generated Silvie corpus
│       └── silvie_conversations.jsonl # Structured training pairs
├── out-silvie/                        # Checkpoints saved here during training
├── model.py                           # GPT model (nanoGPT architecture)
├── train.py                           # Training loop (nanoGPT base)
├── sample.py                          # Inference / sampling
└── configurator.py                    # Config override utility
```

---

## Setup

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip3 install datasets tiktoken numpy tqdm transformers
```

---

## Training

```bash
# Step 1 — Generate Silvie conversation data
python3 data/silvie/generate_training_data.py

# Step 2 — Build training corpus (~1.5 hrs, requires ~25GB disk)
python3 data/silvie/prepare.py

# Step 3 — Train (~17 hrs on A30 24GB)
python3 train.py config/train_silvie.py

# Resume after interruption
python3 train.py config/train_silvie.py --init_from=resume
```

Run inside `screen` to survive SSH disconnects:
```bash
screen -S silvie
# Detach:   Ctrl+A then D
# Reattach: screen -r silvie
```

---

## Inference

```bash
python3 sample.py \
  --out_dir=out-silvie \
  --start="<|user|>Ich brauche einen Kardiologen in München.<|assistant|>" \
  --max_new_tokens=150 \
  --temperature=0.8 \
  --top_k=50
```

---

## Expected Training Progress

| Iter | Time (A30) | Val Loss | Quality |
|------|-----------|----------|---------|
| 0 | 0 min | ~10.98 | Random initialisation |
| 500 | ~3 min | ~6.5 | First checkpoint saved |
| 5,000 | ~30 min | ~4.5 | Basic language patterns |
| 50,000 | ~4.5 hrs | ~3.1 | Coherent text, Silvie emerging |
| 100,000 | ~9 hrs | ~2.95 | Usable responses |
| 200,000 | ~17 hrs | ~2.85 | Full quality |

Checkpoints saved to `out-silvie/ckpt.pt` every 500 iterations.

---

## Conversation Format

```
<|system|>...SYSTEM PROMPT...<|user|>...USER TURN...<|assistant|>...SILVIE RESPONSE...<|end|>
```

---

## Hardware

| | |
|--|--|
| Server OS | Ubuntu 22.04 |
| GPU | 1x NVIDIA A30 24GB (Ampere, compute 8.0) |
| CPU | 16 cores |
| RAM | 31GB |
| Disk | 490GB |

---

**Built with love ❤️, enthusiasm for the future 🚀, and a deep belief in AI technology 🤖 and its potential to change lives 🌍, expand human capability 🧠, and improve the future of technology for everyone ✨**