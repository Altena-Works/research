import json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
import run_bpt_v01_seed as base

dev = base.dev; amp_dtype = base.amp_dtype; use_scaler = base.use_scaler
SEED = int(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "full_seed"

# Static-buffer KV-cache CausalBlock for fair CUDAGraph on Byte-LM too!
class StaticKVByteLM(nn.Module):
    def __init__(self, src_model: base.ByteLM):
        super().__init__()
        self.src = src_model
        self.max_ctx = src_model.max_ctx
        self.n_layers = len(src_model.blocks)
        self.nh = src_model.blocks[0].nh
        self.hd = src_model.blocks[0].hd
        self.register_buffer("k_buf", torch.zeros((self.n_layers, 1, self.nh, self.max_ctx, self.hd), dtype=amp_dtype, device=dev))
        self.register_buffer("v_buf", torch.zeros((self.n_layers, 1, self.nh, self.max_ctx, self.hd), dtype=amp_dtype, device=dev))
        self.register_buffer("attn_mask", torch.full((1, 1, 1, self.max_ctx), float("-inf"), dtype=amp_dtype, device=dev))

    def prefill(self, x):
        self.k_buf.zero_(); self.v_buf.zero_()
        self.attn_mask.fill_(float("-inf"))
        lg, kvs = self.src(x, None, 0)
        T = x.size(1)
        for i, (k, v) in enumerate(kvs):
            self.k_buf[i, :, :, :T, :] = k.to(amp_dtype)
            self.v_buf[i, :, :, :T, :] = v.to(amp_dtype)
        self.attn_mask[:, :, :, :T] = 0.0
        return lg[:, -1:, :].argmax(dim=-1)

    def step_static(self, tok_id, pos_idx):
        # tok_id: [1, 1], pos_idx: [1] long tensor
        h = self.src.tok_emb(tok_id) + self.src.pos_emb(pos_idx).unsqueeze(0)
        self.attn_mask.index_fill_(3, pos_idx, 0.0)
        for i, blk in enumerate(self.src.blocks):
            q, k, v = blk.qkv(blk.ln1(h)).chunk(3, dim=-1)
            q = q.view(1, 1, self.nh, self.hd).transpose(1, 2)
            k = k.view(1, 1, self.nh, self.hd).transpose(1, 2).to(amp_dtype)
            v = v.view(1, 1, self.nh, self.hd).transpose(1, 2).to(amp_dtype)
            self.k_buf[i].index_copy_(2, pos_idx, k)
            self.v_buf[i].index_copy_(2, pos_idx, v)
            y = F.scaled_dot_product_attention(q.to(amp_dtype), self.k_buf[i], self.v_buf[i], attn_mask=self.attn_mask)
            h = h + blk.proj(y.transpose(1, 2).contiguous().view(1, 1, -1))
            h = h + blk.mlp(blk.ln2(h))
        return self.src.head(self.src.ln_f(h))[:, -1:, :].argmax(dim=-1)

def bench_byte_full(seed):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.reset_peak_memory_stats(dev); t0 = time.perf_counter()
    model = base.ByteLM(d_model=320, n_layers=6, n_heads=5, d_ff=1280, max_ctx=600).to(dev)
    n_p = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    tr_t = torch.from_numpy(base.tr_all).long(); BS, T, steps = 32, 256, 1200
    for _ in range(steps):
        st = torch.randint(0, len(tr_t)-T-1, (BS,))
        x = torch.stack([tr_t[s:s+T] for s in st]).to(dev); y = torch.stack([tr_t[s+1:s+T+1] for s in st]).to(dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype): loss = F.cross_entropy(model(x)[0].reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
    model.eval(); bpbs = {}
    with torch.no_grad():
        for dom in ["en", "ja", "py"]:
            ev_t = torch.tensor(np.frombuffer(base.ev_corp[dom][:24576], dtype=np.uint8).copy(), dtype=torch.long)
            tn, tb = 0.0, 0
            for ci in range((len(ev_t)-1)//T):
                x = ev_t[ci*T:(ci+1)*T].unsqueeze(0).to(dev); y = ev_t[ci*T+1:(ci+1)*T+1].unsqueeze(0).to(dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype): lg, _ = model(x)
                tn += float(F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1), reduction="sum").item()); tb += T
            bpbs[dom] = round(tn/(tb*math.log(2.0)), 4)

    init_ids = torch.tensor(np.frombuffer(base.INIT_PROMPT, dtype=np.uint8).copy(), dtype=torch.long, device=dev).unsqueeze(0)
    # 1. Eager KV-cache timing
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype): _ = model(init_ids)
    eager_t = []
    for _ in range(5):
        torch.cuda.synchronize(); tg0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            lg, kvs = model(init_ids, None, 0); nxt = lg[:, -1:, :].argmax(dim=-1); pos = init_ids.size(1)
            for _ in range(511):
                lg, kvs = model(nxt, kvs, pos); nxt = lg[:, -1:, :].argmax(dim=-1); pos += 1
        torch.cuda.synchronize(); eager_t.append(512.0/(time.perf_counter()-tg0))

    # 2. CUDAGraph static-KV timing (fair parity baseline!)
    sm = StaticKVByteLM(model).to(dev).eval()
    s_tok = torch.zeros((1, 1), dtype=torch.long, device=dev)
    s_pos = torch.tensor([64], dtype=torch.long, device=dev)
    s_out = torch.zeros((1, 1), dtype=torch.long, device=dev)
    st_s = torch.cuda.Stream(); st_s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st_s), torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(3): _ = sm.step_static(s_tok, s_pos)
    torch.cuda.current_stream().wait_stream(st_s)
    g_b = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_b), torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        s_out.copy_(sm.step_static(s_tok, s_pos))
    pos_tensors = [torch.tensor([64 + i], dtype=torch.long, device=dev) for i in range(511)]
    graph_t = []
    for _ in range(5):
        torch.cuda.synchronize(); tg0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            nxt = sm.prefill(init_ids)
            for i in range(511):
                s_tok.copy_(nxt); s_pos.copy_(pos_tensors[i]); g_b.replay(); nxt = s_out
        torch.cuda.synchronize(); graph_t.append(512.0/(time.perf_counter()-tg0))

    return {"params": n_p, "params_M": round(n_p/1e6, 3), "train_bytes": BS*T*steps, "bpb": bpbs,
            "mean_bpb": round(float(np.mean(list(bpbs.values()))), 4),
            "eager_trials_bps": [round(x, 1) for x in eager_t], "eager_med_bps": round(float(np.median(eager_t)), 1),
            "graph_trials_bps": [round(x, 1) for x in graph_t], "graph_med_bps": round(float(np.median(graph_t)), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev)/(1024**2), 1), "train_sec": round(time.perf_counter()-t0, 1)}

def bench_bpt_full(seed, K, d_e, d_L, byte_p, use_cb=True, use_bij=True, use_spec=True):
    torch.manual_seed(seed); np.random.seed(seed); torch.cuda.reset_peak_memory_stats(dev); t0 = time.perf_counter()
    # Reuse flexible BPT supporting ablations
    class FlexBPT(base.BijectivePatchTransformer):
        def __init__(self):
            super().__init__(K=K, d_e=d_e if use_bij else 320, d_G=320, L_G=5, H_G=5, d_ffG=1280, d_L=d_L, L_L=2, H_L=4, d_ffL=512, max_ctx=512)
            self.use_cb = use_cb; self.use_bij = use_bij
            if not use_bij: self.patch_in = nn.Identity()
            self.byte_emb_loc = nn.Embedding(257, d_L)
        def encode_patches(self, patches):
            if self.use_bij: return super().encode_patches(patches)
            return self.byte_emb_in(patches).mean(dim=2)
        def forward_local(self, prev_bytes, cur_prefix_bytes, c_vec):
            if self.use_cb: return super().forward_local(prev_bytes, cur_prefix_bytes, c_vec)
            bos = torch.full((cur_prefix_bytes.size(0), 1), 256, dtype=torch.long, device=cur_prefix_bytes.device)
            seq_b = torch.cat([bos, cur_prefix_bytes], dim=1)
            pos = torch.arange(self.K, device=seq_b.device)
            x = self.byte_emb_loc(seq_b) + self.pos_loc(pos) + c_vec
            for blk in self.loc_blocks: x, _ = blk(x, None)
            return self.loc_head(self.ln_l(x))

    model = FlexBPT().to(dev)
    n_p = sum(p.numel() for p in model.parameters())
    assert n_p <= byte_p, f"BPT {n_p} > ByteLM {byte_p}"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    tr_t = torch.from_numpy(base.tr_all).long(); BS, pred_b, steps = 32, 256, 1200; wl = pred_b + K
    for _ in range(steps):
        st = torch.randint(0, len(tr_t)-wl-1, (BS,))
        x = torch.stack([tr_t[s:s+wl] for s in st]).to(dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            ll, ld = model.forward_train(x); loss = ll + 0.1 * ld
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
    model.eval(); bpbs = {}
    with torch.no_grad():
        for dom in ["en", "ja", "py"]:
            ev_t = torch.tensor(np.frombuffer(base.ev_corp[dom][:24576], dtype=np.uint8).copy(), dtype=torch.long)
            tn, tb = 0.0, 0
            for ci in range((len(ev_t)-K)//pred_b):
                x = ev_t[ci*pred_b:ci*pred_b+wl].unsqueeze(0).to(dev)
                with torch.amp.autocast("cuda", dtype=amp_dtype): ll, _ = model.forward_train(x)
                tn += float(ll.item())*pred_b; tb += pred_b
            bpbs[dom] = round(tn/(tb*math.log(2.0)), 4)

    # Capture CUDAGraph for static-shape forward_local
    s_prev = torch.zeros((1, K), dtype=torch.long, device=dev)
    s_cur = torch.zeros((1, K-1), dtype=torch.long, device=dev)
    s_cvec = torch.zeros((1, K, d_L), dtype=amp_dtype, device=dev)
    s_preds = torch.zeros((K,), dtype=torch.long, device=dev)
    st_s = torch.cuda.Stream(); st_s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st_s), torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(3): _ = model.forward_local(s_prev, s_cur, s_cvec)[0].argmax(dim=-1)
    torch.cuda.current_stream().wait_stream(st_s)
    g_loc = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_loc), torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
        s_preds.copy_(model.forward_local(s_prev, s_cur, s_cvec)[0].argmax(dim=-1))

    def dec_graph_spec(prev_b, c_vec):
        cur_full = model.draft_head(c_vec).argmax(dim=-1)[0].clone()
        s_prev.copy_(prev_b); s_cvec.copy_(c_vec); accepted, npass = 0, 0
        while accepted < K:
            npass += 1; s_cur.copy_(cur_full[:-1].unsqueeze(0)); g_loc.replay()
            mism = (s_preds[accepted:] != cur_full[accepted:]).nonzero(as_tuple=False)
            if mism.numel() == 0: accepted = K
            else: fm = accepted + int(mism[0].item()); cur_full[fm] = s_preds[fm]; accepted = fm + 1
        return cur_full, npass

    def dec_graph_seq(prev_b, c_vec):
        cur_full = torch.zeros((K,), dtype=torch.long, device=dev)
        s_prev.copy_(prev_b); s_cvec.copy_(c_vec)
        for j in range(K):
            s_cur.copy_(cur_full[:-1].unsqueeze(0)); g_loc.replay(); cur_full[j] = s_preds[j]
        return cur_full, K

    init_p = torch.tensor(np.frombuffer(base.INIT_PROMPT, dtype=np.uint8).copy(), dtype=torch.long, device=dev).view(1, len(base.INIT_PROMPT)//K, K)
    mism = 0
    if use_spec:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            hg, kvu = model.forward_global(model.encode_patches(init_p), None, 0); pb = init_p[:, -1, :]
            for su in range(8):
                cv = model.split_proj(hg[:, -1:, :]).view(1, K, d_L)
                so, _ = dec_graph_spec(pb, cv)
                if model.decode_patch_seq(pb, cv) != so.tolist(): mism += 1
                pb = so.unsqueeze(0); hg, kvu = model.forward_global(model.encode_patches(pb.unsqueeze(1)), kvu, init_p.size(1)+su)
        assert mism == 0

    ngp = 512 // K; gt, pcnt = [], []
    for _ in range(5):
        torch.cuda.synchronize(); tg0 = time.perf_counter(); tp = 0
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            hg, kvs = model.forward_global(model.encode_patches(init_p), None, 0); pb = init_p[:, -1, :]; pos = init_p.size(1)
            for pi in range(ngp):
                cv = model.split_proj(hg[:, -1:, :]).view(1, K, d_L)
                np_b, npass = dec_graph_spec(pb, cv) if use_spec else dec_graph_seq(pb, cv)
                tp += npass; pb = np_b.unsqueeze(0)
                if pi + 1 < ngp: hg, kvs = model.forward_global(model.encode_patches(pb.unsqueeze(1)), kvs, pos); pos += 1
        torch.cuda.synchronize(); gt.append(512.0/(time.perf_counter()-tg0)); pcnt.append(tp/ngp)

    return {"K": K, "params": n_p, "params_M": round(n_p/1e6, 3), "train_bytes": BS*pred_b*steps, "bpb": bpbs,
            "mean_bpb": round(float(np.mean(list(bpbs.values()))), 4), "mismatch": mism,
            "passes": round(float(np.mean(pcnt)), 2), "graph_trials_bps": [round(x, 1) for x in gt],
            "graph_med_bps": round(float(np.median(gt)), 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated(dev)/(1024**2), 1), "train_sec": round(time.perf_counter()-t0, 1)}

if MODE == "full_seed":
    rb = bench_byte_full(SEED)
    r4 = bench_bpt_full(SEED, 4, 64, 192, rb["params"])
    r16 = bench_bpt_full(SEED, 16, 16, 128, rb["params"])
    for r in (r4, r16):
        r["vs_eager_byte_x"] = round(r["graph_med_bps"] / rb["eager_med_bps"], 2)
        r["vs_graph_byte_x"] = round(r["graph_med_bps"] / rb["graph_med_bps"], 2)
        r["delta_bpb"] = round(r["mean_bpb"] - rb["mean_bpb"], 4)
    out = {"seed": SEED, "byte_lm": rb, "bpt_k4": r4, "bpt_k16": r16}
    print(f"=== FULL_SEED_{SEED}_START ===")
    print(json.dumps(out, indent=2))
    print(f"=== FULL_SEED_{SEED}_END ===")
elif MODE == "ablations":
    bp = 7746560
    r_full = bench_bpt_full(42, 16, 16, 128, bp, True, True, True)
    r_nocb = bench_bpt_full(42, 16, 16, 128, bp, False, True, True)
    r_nobij = bench_bpt_full(42, 16, 16, 128, bp, True, False, True)
    r_nospec = bench_bpt_full(42, 16, 16, 128, bp, True, True, False)
    out = {"full": r_full, "no_cross_boundary": r_nocb, "no_bijective_meanpool": r_nobij, "no_self_spec_seq": r_nospec}
    print("=== ABLATIONS_1200_START ===")
    print(json.dumps(out, indent=2))
    print("=== ABLATIONS_1200_END ===")
