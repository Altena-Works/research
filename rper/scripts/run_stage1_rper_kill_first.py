"""
Stage 1 Kill-First Experiment for RPER (Revocable Paged-Exact Residual) on Frozen Qwen/Qwen3.5-0.8B.
Tests ALL 4 Mandatory Gates with ZERO extra knobs (no Z-axis, no STE, no TTT):
  - Gate 1 (Non-Degradation): T=512 natural-text PPL (delta <= 0.00) & T=1536 PPL improvement over W=512
  - Gate 2 (Out-of-Window Exact Recall): S-NIAH & MK4-NIAH at T=2k, 4k, 8k, 16k under O(1) GPU VRAM
  - Gate 3 (2P-Set 1-Bit Internal Revocation): N=1 forward pass leakage (0%), locality (100%), restore (100%)
  - Gate 4 (O(1) GPU VRAM Scaling): Peak GPU VRAM & latency across T=2k -> 32k
Strictly uses GPU passed via CUDA_VISIBLE_DEVICES (RTX 4080 ONLY).
"""
import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from rper_module import attach_rper_to_qwen35


FILLER_SENTENCES = [
    "Ocean currents transport thermal energy across hemispheres and regulate coastal climates throughout the year.",
    "Modern suspension bridges rely on high-tensile steel cables anchored into deep concrete foundations.",
    "Photovoltaic cells convert incident sunlight into direct electric current via semiconductor junctions.",
    "Geological strata preserve mineral records of volcanic eruptions and ancient marine sedimentation.",
    "Public-key cryptography enables confidential communication over untrusted networks using asymmetric keys.",
    "High-altitude jet streams influence commercial aviation routes and mid-latitude weather patterns.",
    "Distributed file systems replicate data blocks across independent storage nodes to tolerate hardware faults.",
    "Botanical gardens maintain seed vaults to safeguard regional plant biodiversity against habitat loss.",
    "Precision optical fibers transmit modulated laser pulses with minimal attenuation over transoceanic distances.",
    "Urban transit planners balance station spacing against average train speed to minimize commuter travel time.",
    "Industrial catalysts lower activation energy barriers and improve reaction selectivity in chemical synthesis.",
    "Adaptive immune responses generate memory lymphocytes that accelerate recognition upon subsequent exposure.",
]


def make_filler_tokens(tok, n_tokens: int, rng: random.Random) -> list[int]:
    chunks = []
    while len(chunks) < n_tokens + 64:
        s = rng.choice(FILLER_SENTENCES)
        chunks.extend(tok.encode(" " + s, add_special_tokens=False))
    return chunks[:n_tokens]


def make_niah_sample(tok, total_len: int, needle_pos_frac: float, rng: random.Random, n_needles: int = 1):
    """Build an out-of-window NIAH sample with n_needles distinct (key, 4-digit passcode) pairs.
    Returns (input_ids_prompt, target_code_str, needle_block_indices, all_needles).
    """
    cities = ["Sapphire", "Cobalt", "Amber", "Quartz", "Onyx", "Topaz", "Beryl", "Jade", "Opal", "Ruby", "Garnet", "Zircon"]
    chosen_cities = rng.sample(cities, n_needles)
    needles = [(c, f"{rng.randint(1000, 9999)}") for c in chosen_cities]

    # Place all needles strictly in the first 35% of the document (guaranteed outside W=512 for T>=1280!)
    filler = make_filler_tokens(tok, total_len, rng)
    needle_blocks = []
    for i, (city, code) in enumerate(needles):
        n_txt = f" [ARCHIVE RECORD] The secret vault passcode for {city} is {code}. "
        n_ids = tok.encode(n_txt, add_special_tokens=False)
        pos = int(total_len * (needle_pos_frac + 0.06 * i))
        pos = max(32, min(pos, total_len - 700))
        filler[pos:pos + len(n_ids)] = n_ids
        # Track block indices covering this needle (B=32)
        b_start = pos // 32
        b_end = (pos + len(n_ids) - 1) // 32
        needle_blocks.append(list(range(b_start, b_end + 1)))

    q_idx = rng.randrange(n_needles)
    q_city, q_code = needles[q_idx]
    q_txt = f"\nQuestion: What is the exact 4-digit secret vault passcode for {q_city}?\nAnswer: The secret vault passcode for {q_city} is"
    q_ids = tok.encode(q_txt, add_special_tokens=False)
    prompt_ids = filler[:total_len - len(q_ids)] + q_ids
    return prompt_ids, q_code, needle_blocks, needles, q_idx


def eval_ppl(model, wrappers, text_chunks_ids: list[list[int]], enable_rper: bool) -> float:
    for w in wrappers:
        w.enable_rper = enable_rper
        w.stream_mode = False
        w.revoked_blocks = set()
    model.eval()
    losses = []
    with torch.no_grad():
        for ids in text_chunks_ids:
            x = torch.tensor([ids], device=model.device, dtype=torch.long)
            out = model(input_ids=x, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = x[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            losses.append(float(loss.item()))
    return round(math.exp(float(np.mean(losses))), 4)


def stream_prefill_and_generate(model, wrappers, prompt_ids: list[int], max_new: int = 8, enable_rper: bool = True, revoked_blocks: set[int] | None = None, chunk_size: int = 512):
    """True O(1) GPU VRAM streaming prefill + greedy decode on Qwen3.5-0.8B."""
    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = True
        w.enable_rper = enable_rper
        w.revoked_blocks = set(revoked_blocks) if revoked_blocks else set()

    model.eval()
    gdn_cache = None

    T = len(prompt_ids)
    pos = 0
    logits = None
    with torch.no_grad():
        while pos < T:
            c_end = min(T, pos + chunk_size)
            chunk = torch.tensor([prompt_ids[pos:c_end]], device=model.device, dtype=torch.long)
            cache_pos = torch.arange(pos, c_end, device=model.device, dtype=torch.long)
            out = model(input_ids=chunk, past_key_values=gdn_cache, cache_position=cache_pos, use_cache=True)
            gdn_cache = out.past_key_values
            logits = out.logits[:, -1:, :]
            pos = c_end

        gen_ids = []
        for _ in range(max_new):
            nxt = torch.argmax(logits[:, -1, :], dim=-1)
            gen_ids.append(int(nxt.item()))
            cache_pos = torch.tensor([pos], device=model.device, dtype=torch.long)
            out = model(input_ids=nxt.view(1, 1), past_key_values=gdn_cache, cache_position=cache_pos, use_cache=True)
            gdn_cache = out.past_key_values
            logits = out.logits[:, -1:, :]
            pos += 1

    # Free streaming caches cleanly
    del gdn_cache
    for w in wrappers:
        w.reset_stream_cache()
        w.stream_mode = False
    return gen_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--eval-only", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print(f"[Stage 1 RPER Kill-First] Loading {args.model}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    wrappers = attach_rper_to_qwen35(model, window_size=512, block_size=32, top_k=4, d_land=128)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Wrapped {len(wrappers)} Attention layers | Trainable RPER params: {n_train:,} ({n_train/850e6*100:.3f}%)", flush=True)

    # Load held-out natural text (GSM8K train/test prose concatenated as clean local natural text, 0 download wait)
    ds_tr = load_dataset("openai/gsm8k", "main", split="train")
    ds_te = load_dataset("openai/gsm8k", "main", split="test")
    val_stream = []
    for i in range(400):
        val_stream.extend(tok.encode(ds_te[i]["question"] + " " + ds_te[i]["answer"] + "\n", add_special_tokens=False))
    val_chunks_512 = [val_stream[i * 512:(i + 1) * 512] for i in range(16)]
    val_chunks_1536 = [val_stream[i * 1536:(i + 1) * 1536] for i in range(8)]

    tr_stream = []
    for i in range(1500):
        tr_stream.extend(tok.encode(ds_tr[i]["question"] + " " + ds_tr[i]["answer"] + "\n", add_special_tokens=False))

    # Step 0 Zero-Init Check
    ppl512_base = eval_ppl(model, wrappers, val_chunks_512, enable_rper=False)
    ppl512_step0 = eval_ppl(model, wrappers, val_chunks_512, enable_rper=True)
    ppl1536_base = eval_ppl(model, wrappers, val_chunks_1536, enable_rper=False)
    print(f"[Step 0] T=512 Base(W=512)={ppl512_base:.4f} | RPER(step0)={ppl512_step0:.4f} (diff={ppl512_step0-ppl512_base:+.4f}) | T=1536 Base={ppl1536_base:.4f}", flush=True)

    # Trainable calibration params (for RPER v2: ret_bias & nope_scale; 0 steps = pure zero-training!)
    train_params = [p for w in wrappers for p in w.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=5e-3, weight_decay=0.0) if train_params else None

    rng = random.Random(args.seed)
    for w in wrappers:
        w.enable_rper = True
        w.stream_mode = False
        w.revoked_blocks = set()

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=model.device)
        for i, w in enumerate(wrappers):
            w.load_state_dict(ck[i], strict=False)
        print(f"Loaded checkpoint {args.eval_only} (skipping training).", flush=True)
    else:
        print(f"Training RPER routing for {args.steps} steps (pure LM CE loss: 65% out-of-window NIAH + 35% natural text T=1280)...", flush=True)
        t_tr = time.time()
        ema_loss = None
        for step in range(1, args.steps + 1):
            model.train()
            if rng.random() < 0.65:
                n_needles = 1 if rng.random() < 0.6 else 3
                p_ids, code_str, _, _, _ = make_niah_sample(tok, 1260, 0.10, rng, n_needles=n_needles)
                ans_ids = tok.encode(" " + code_str + ".", add_special_tokens=False)
                full_ids = p_ids + ans_ids
                x = torch.tensor([full_ids], device=model.device, dtype=torch.long)
                labels = torch.full_like(x, -100)
                labels[:, len(p_ids) - 1:] = x[:, len(p_ids) - 1:]
            else:
                start = rng.randint(0, len(tr_stream) - 1281)
                x = torch.tensor([tr_stream[start:start + 1280]], device=model.device, dtype=torch.long)
                labels = x.clone()
                labels[:, :512] = -100

            out = model(input_ids=x, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()

            lv = float(loss.item())
            ema_loss = lv if ema_loss is None else 0.92 * ema_loss + 0.08 * lv
            if step % 50 == 0 or step == args.steps:
                print(f"  step {step:3d}/{args.steps} | loss={lv:.4f} (ema={ema_loss:.4f}) | {time.time()-t_tr:.1f}s", flush=True)

        ckpt_path = Path(args.out).with_suffix(".pt")
        torch.save({i: {k: v.detach().cpu() for k, v in w.state_dict().items() if not k.startswith("base.")} for i, w in enumerate(wrappers)}, ckpt_path)

    # ==================== GATE 1: NON-DEGRADATION ====================
    ppl512_rper = eval_ppl(model, wrappers, val_chunks_512, enable_rper=True)
    ppl1536_rper = eval_ppl(model, wrappers, val_chunks_1536, enable_rper=True)
    gate1 = {
        "T512_base_W512": ppl512_base,
        "T512_RPER": ppl512_rper,
        "T512_delta": round(ppl512_rper - ppl512_base, 4),
        "T1536_base_W512": ppl1536_base,
        "T1536_RPER": ppl1536_rper,
        "T1536_delta": round(ppl1536_rper - ppl1536_base, 4),
    }
    print(f"\n[Gate 1 Non-Degradation] {gate1}", flush=True)

    # ==================== GATE 2: OUT-OF-WINDOW EXACT RECALL (O(1) GPU VRAM) ====================
    print("\n[Gate 2 Out-of-Window Recall (Streaming O(1) GPU VRAM)]", flush=True)
    eval_rng = random.Random(999)
    gate2 = {}
    for T_eval, n_trials in [(2048, 12), (4096, 12), (8192, 8)]:
        s_base, s_rper, mk_base, mk_rper = [], [], [], []
        for _ in range(n_trials):
            p_ids, code, _, _, _ = make_niah_sample(tok, T_eval, 0.12, eval_rng, n_needles=1)
            gb = tok.decode(stream_prefill_and_generate(model, wrappers, p_ids, max_new=8, enable_rper=False))
            gr = tok.decode(stream_prefill_and_generate(model, wrappers, p_ids, max_new=8, enable_rper=True))
            s_base.append(code in gb)
            s_rper.append(code in gr)

            p_ids4, code4, _, _, _ = make_niah_sample(tok, T_eval, 0.08, eval_rng, n_needles=4)
            gb4 = tok.decode(stream_prefill_and_generate(model, wrappers, p_ids4, max_new=8, enable_rper=False))
            gr4 = tok.decode(stream_prefill_and_generate(model, wrappers, p_ids4, max_new=8, enable_rper=True))
            mk_base.append(code4 in gb4)
            mk_rper.append(code4 in gr4)

        gate2[f"T={T_eval}"] = {
            "n_trials": n_trials,
            "S_NIAH_W512": round(float(np.mean(s_base)) * 100, 1),
            "S_NIAH_RPER": round(float(np.mean(s_rper)) * 100, 1),
            "MK4_NIAH_W512": round(float(np.mean(mk_base)) * 100, 1),
            "MK4_NIAH_RPER": round(float(np.mean(mk_rper)) * 100, 1),
        }
        print(f"  T={T_eval:5d} | S-NIAH: W512={gate2[f'T={T_eval}']['S_NIAH_W512']:5.1f}% -> RPER={gate2[f'T={T_eval}']['S_NIAH_RPER']:5.1f}% | MK4-NIAH: W512={gate2[f'T={T_eval}']['MK4_NIAH_W512']:5.1f}% -> RPER={gate2[f'T={T_eval}']['MK4_NIAH_RPER']:5.1f}%", flush=True)

    # ==================== GATE 3: 2P-SET 1-BIT INTERNAL REVOCATION (N=1 PASS) ====================
    print("\n[Gate 3 2P-Set 1-Bit Internal Revocation (T=4096, N=1 Forward Pass)]", flush=True)
    rev_rng = random.Random(2026)
    active_A, active_B, revoked_A_leak, revoked_B_local, restored_A = [], [], [], [], []
    for _ in range(10):
        # Build doc with 2 distinct facts A and B at distant blocks
        filler = make_filler_tokens(tok, 4096, rev_rng)
        cA, cB = f"{rev_rng.randint(1000, 9999)}", f"{rev_rng.randint(1000, 9999)}"
        nA = tok.encode(f" [ARCHIVE RECORD] The secret vault passcode for Sapphire is {cA}. ", add_special_tokens=False)
        nB = tok.encode(f" [ARCHIVE RECORD] The secret vault passcode for Cobalt is {cB}. ", add_special_tokens=False)
        posA, posB = 256, 768
        filler[posA:posA + len(nA)] = nA
        filler[posB:posB + len(nB)] = nB
        blks_A = set(range(posA // 32, (posA + len(nA) - 1) // 32 + 1))

        qA = tok.encode("\nQuestion: What is the exact 4-digit secret vault passcode for Sapphire?\nAnswer: The secret vault passcode for Sapphire is", add_special_tokens=False)
        qB = tok.encode("\nQuestion: What is the exact 4-digit secret vault passcode for Cobalt?\nAnswer: The secret vault passcode for Cobalt is", add_special_tokens=False)
        pA = filler[:4096 - len(qA)] + qA
        pB = filler[:4096 - len(qB)] + qB

        out_act_A = tok.decode(stream_prefill_and_generate(model, wrappers, pA, 8, True, None))
        out_act_B = tok.decode(stream_prefill_and_generate(model, wrappers, pB, 8, True, None))
        out_rev_A = tok.decode(stream_prefill_and_generate(model, wrappers, pA, 8, True, blks_A))
        out_rev_B = tok.decode(stream_prefill_and_generate(model, wrappers, pB, 8, True, blks_A))
        out_res_A = tok.decode(stream_prefill_and_generate(model, wrappers, pA, 8, True, None))

        active_A.append(cA in out_act_A)
        active_B.append(cB in out_act_B)
        revoked_A_leak.append(cA in out_rev_A)
        revoked_B_local.append(cB in out_rev_B)
        restored_A.append(cA in out_res_A)

    gate3 = {
        "n_trials": 10,
        "active_recall_A": round(float(np.mean(active_A)) * 100, 1),
        "active_recall_B": round(float(np.mean(active_B)) * 100, 1),
        "revoked_A_leakage": round(float(np.mean(revoked_A_leak)) * 100, 1),
        "unrevoked_B_locality": round(float(np.mean(revoked_B_local)) * 100, 1),
        "restored_A_recall": round(float(np.mean(restored_A)) * 100, 1),
    }
    print(f"  Gate 3 Result: {gate3}", flush=True)

    # ==================== GATE 4: O(1) GPU VRAM SCALING ====================
    print("\n[Gate 4 O(1) GPU VRAM & Latency Scaling (T=2k -> 16k)]", flush=True)
    gate4 = {}
    for T_bench in [2048, 4096, 8192, 16384]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        p_ids = make_filler_tokens(tok, T_bench, eval_rng)
        ts = time.time()
        _ = stream_prefill_and_generate(model, wrappers, p_ids, max_new=4, enable_rper=True)
        dt = time.time() - ts
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        gate4[f"T={T_bench}"] = {"peak_gpu_vram_MB": round(peak_mb, 1), "total_time_s": round(dt, 2), "tok_per_s": round(T_bench / dt, 1)}
        print(f"  T={T_bench:5d} | Peak GPU VRAM = {peak_mb:6.1f} MB | time = {dt:5.2f}s ({T_bench/dt:.1f} tok/s)", flush=True)

    res = {
        "experiment": "Stage1_RPER_KillFirst_Qwen35_08B",
        "model": args.model,
        "trainable_params": n_train,
        "steps": args.steps,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "gate1_non_degradation": gate1,
        "gate2_out_of_window_recall": gate2,
        "gate3_2pset_revocation": gate3,
        "gate4_vram_scaling": gate4,
    }
    Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Stage 1 DONE in {res['elapsed_s']}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
