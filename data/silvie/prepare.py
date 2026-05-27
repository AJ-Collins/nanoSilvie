"""
data/silvie/prepare.py
======================
Builds the full Silvie training corpus by combining:
  1. OpenWebText       — general English web knowledge (~9B tokens)
  2. German Wikipedia  — German language + world knowledge (~600M tokens)
  3. Silvie conversations — identity/persona, repeated heavily

Output:
  train.bin  — uint16 GPT-2 BPE token ids
  val.bin    — uint16 GPT-2 BPE token ids

Usage:
  cd nanoSilvie
  python data/silvie/prepare.py
"""

import os
import numpy as np
from tqdm import tqdm
import tiktoken
from datasets import load_dataset

# ─────────────────────────────────────────────────────────────────
# CONFIG — tweak these if needed
# ─────────────────────────────────────────────────────────────────
NUM_PROC               = 8       # 16 cores // 2 CPU cores for tokenization (set to cpu_count // 2)
NUM_PROC_LOAD          = 8       # CPU cores for dataset download
SILVIE_REPEAT          = 80      # how many times to repeat Silvie data
VAL_SPLIT_RATIO        = 0.0005  # matches original openwebtext split
INCLUDE_WIKI_DE        = True    # set False to skip German Wikipedia (saves time)
INCLUDE_OPENWEBTEXT    = True    # set False to skip OpenWebText (saves disk)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
SILVIE_TXT = os.path.join(OUTPUT_DIR, "silvie_train.txt")

enc = tiktoken.get_encoding("gpt2")

# ─────────────────────────────────────────────────────────────────
# TOKENIZER HELPERS
# ─────────────────────────────────────────────────────────────────
def process(example):
    """Used by dataset.map() — tokenizes a single text example."""
    ids = enc.encode_ordinary(example["text"])
    ids.append(enc.eot_token)
    return {"ids": ids, "len": len(ids)}


def tokens_from_text(text: str) -> list:
    """Tokenize a raw string directly."""
    ids = enc.encode_ordinary(text)
    ids.append(enc.eot_token)
    return ids


def write_bin(token_list: np.ndarray, path: str):
    """Write a numpy uint16 array to a .bin file."""
    arr = np.array(token_list, dtype=np.uint16)
    arr.tofile(path)
    print(f"  Written: {path}  ({len(arr):,} tokens, {len(arr)*2/1e9:.2f} GB)")


# ─────────────────────────────────────────────────────────────────
# STAGE 1 — OPENWEBTEXT
# ─────────────────────────────────────────────────────────────────
owt_train_tokens = []
owt_val_tokens   = []

if INCLUDE_OPENWEBTEXT:
    print("\n[1/3] Loading OpenWebText (~54 GB download, be patient)...")
    owt = load_dataset("openwebtext", num_proc=NUM_PROC_LOAD)

    # Split into train / val exactly like original nanoGPT prepare.py
    split_owt = owt["train"].train_test_split(
        test_size=VAL_SPLIT_RATIO, seed=2357, shuffle=True
    )
    split_owt["val"] = split_owt.pop("test")

    tokenized_owt = split_owt.map(
        process,
        remove_columns=["text"],
        desc="Tokenizing OpenWebText",
        num_proc=NUM_PROC,
    )

    print("  Collecting OpenWebText tokens...")
    for split_name, dset in tokenized_owt.items():
        total_batches = 1024
        arr_len = int(np.sum(dset["len"], dtype=np.uint64))
        buf = np.empty(arr_len, dtype=np.uint16)
        idx = 0
        for batch_idx in tqdm(range(total_batches), desc=f"  OWT {split_name}"):
            batch = dset.shard(
                num_shards=total_batches, index=batch_idx, contiguous=True
            ).with_format("numpy")
            chunk = np.concatenate(batch["ids"])
            buf[idx : idx + len(chunk)] = chunk
            idx += len(chunk)
        if split_name == "train":
            owt_train_tokens = buf
            print(f"  OWT train tokens: {len(owt_train_tokens):,}")
        else:
            owt_val_tokens = buf
            print(f"  OWT val tokens:   {len(owt_val_tokens):,}")
else:
    print("\n[1/3] OpenWebText skipped (INCLUDE_OPENWEBTEXT=False)")


# ─────────────────────────────────────────────────────────────────
# STAGE 2 — GERMAN WIKIPEDIA
# ─────────────────────────────────────────────────────────────────
wiki_train_tokens = []
wiki_val_tokens   = []

if INCLUDE_WIKI_DE:
    print("\n[2/3] Loading German Wikipedia...")
    wiki_de = load_dataset(
        "wikipedia",
        "20220301.de",
        split="train",
        num_proc=NUM_PROC_LOAD,
        trust_remote_code=True,
    )
    print(f"  Articles: {len(wiki_de):,}")

    tokenized_wiki = wiki_de.map(
        process,
        remove_columns=["text", "title", "url"],
        desc="Tokenizing DE Wikipedia",
        num_proc=NUM_PROC,
    )

    wiki_tmp = os.path.join(OUTPUT_DIR, "wiki_tmp.bin")
    total_wiki_tokens = int(np.sum(tokenized_wiki["len"], dtype=np.uint64))
    wiki_arr = np.memmap(wiki_tmp, dtype=np.uint16, mode="w+", shape=(total_wiki_tokens,))
    
    idx = 0
    total_batches = 256
    for batch_idx in tqdm(range(total_batches), desc="  Collecting wiki tokens"):
        batch = tokenized_wiki.shard(
            num_shards=total_batches, index=batch_idx, contiguous=True
        ).with_format("numpy")
        chunk = np.concatenate(batch["ids"])
        wiki_arr[idx : idx + len(chunk)] = chunk
        idx += len(chunk)
    wiki_arr.flush()

    # Split into train/val
    split_at = int(total_wiki_tokens * 0.95)
    wiki_train_tokens = np.array(wiki_arr[:split_at], dtype=np.uint16)
    wiki_val_tokens   = np.array(wiki_arr[split_at:], dtype=np.uint16)
    del wiki_arr
    os.remove(wiki_tmp)
    print(f"  Wiki DE train tokens: {len(wiki_train_tokens):,}")
    print(f"  Wiki DE val tokens:   {len(wiki_val_tokens):,}")
else:
    print("\n[2/3] German Wikipedia skipped (INCLUDE_WIKI_DE=False)")


# ─────────────────────────────────────────────────────────────────
# STAGE 3 — SILVIE CONVERSATIONS
# ─────────────────────────────────────────────────────────────────
print(f"\n[3/3] Loading Silvie training data (repeat x{SILVIE_REPEAT})...")

if not os.path.exists(SILVIE_TXT):
    raise FileNotFoundError(
        f"\n✗ silvie_train.txt not found at:\n  {SILVIE_TXT}\n"
        "Run generate_training_data.py first:\n"
        "  python data/silvie/generate_training_data.py"
    )

with open(SILVIE_TXT, "r", encoding="utf-8") as f:
    silvie_text = f.read()

silvie_single = tokens_from_text(silvie_text)
print(f"  Silvie tokens (1 pass): {len(silvie_single):,}")

silvie_all = np.array(silvie_single * SILVIE_REPEAT, dtype=np.uint16)
print(f"  Silvie tokens (x{SILVIE_REPEAT}): {len(silvie_all):,}")

# 5% of Silvie data goes to validation so the model is also
# evaluated on its Silvie-specific behaviour
silvie_split = int(len(silvie_all) * 0.95)
silvie_train_tokens = silvie_all[:silvie_split]
silvie_val_tokens   = silvie_all[silvie_split:]


# ─────────────────────────────────────────────────────────────────
# COMBINE & WRITE — using memmap to avoid RAM overflow
# ─────────────────────────────────────────────────────────────────
print("\nCombining all corpora...")

train_path = os.path.join(OUTPUT_DIR, "train.bin")
val_path   = os.path.join(OUTPUT_DIR, "val.bin")

# Calculate total sizes first
total_train = 0
total_val   = 0

if len(owt_train_tokens) > 0:
    total_train += len(owt_train_tokens)
    total_val   += len(owt_val_tokens)

if len(wiki_train_tokens) > 0:
    total_train += len(wiki_train_tokens)
    total_val   += len(wiki_val_tokens)

total_train += len(silvie_train_tokens)
total_val   += len(silvie_val_tokens)

print(f"Total train tokens : {total_train:,}")
print(f"Total val tokens   : {total_val:,}")

# Write train.bin via memmap
print("\nWriting train.bin...")
train_arr = np.memmap(train_path, dtype=np.uint16, mode="w+", shape=(total_train,))
idx = 0
for part_name, part in [
    ("OWT train",    owt_train_tokens   if len(owt_train_tokens) > 0   else np.array([], dtype=np.uint16)),
    ("Wiki train",   wiki_train_tokens  if len(wiki_train_tokens) > 0  else np.array([], dtype=np.uint16)),
    ("Silvie train", silvie_train_tokens),
]:
    if len(part) == 0:
        continue
    print(f"  Appending {part_name}: {len(part):,} tokens")
    train_arr[idx : idx + len(part)] = part
    idx += len(part)
train_arr.flush()
del train_arr
print(f"  train.bin written: {total_train*2/1e9:.2f} GB")

# Write val.bin via memmap
print("\nWriting val.bin...")
val_arr = np.memmap(val_path, dtype=np.uint16, mode="w+", shape=(total_val,))
idx = 0
for part_name, part in [
    ("OWT val",    owt_val_tokens   if len(owt_val_tokens) > 0   else np.array([], dtype=np.uint16)),
    ("Wiki val",   wiki_val_tokens  if len(wiki_val_tokens) > 0  else np.array([], dtype=np.uint16)),
    ("Silvie val", silvie_val_tokens),
]:
    if len(part) == 0:
        continue
    print(f"  Appending {part_name}: {len(part):,} tokens")
    val_arr[idx : idx + len(part)] = part
    idx += len(part)
val_arr.flush()
del val_arr
print(f"  val.bin written: {total_val*2/1e9:.2f} GB")

print("\n✓ Done! Files written:")
print(f"  {train_path}")
print(f"  {val_path}")
print("\nNext step:")
print("  python train.py config/train_silvie.py")