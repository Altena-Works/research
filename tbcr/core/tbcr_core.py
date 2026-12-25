"""TBCR-Core v3: Minimal 2-hook context reconstruction middleware for Pi Harness.

Zero extra LLM calls, metadata-free, preserving non-episodic fact stores (WikiBigEdit T1).
Episodic upgrades:
  1. Bidirectional embedding interpolation + exchange-unit BM25 + asymmetric RRF
     + speaker-masked event query + Gram-Schmidt orthogonal residual expansion.
  2. Bidirectional window reranking (prev+cur / cur+next) + safe episodic Soft ID tie-breaker
     + low-confidence RRF-CE rank fusion.
  3. Score-variance adaptive budget packing (Peaked 500 tok / Flat 780 tok)
     + session-dispersed MMR + timestamp header grouping.
  4. Declarative Deixis Normalization phi_decl(u) + Counterfactual Attribution Margin
     Lambda_swap^canon + Dual Conformal Abstention Gate (attribution vs relevance floor).
"""
from __future__ import annotations

from collections import Counter
import math
import os
import re
import time
import unicodedata
from typing import Any

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")

TOKEN_RE = re.compile(r"[a-z0-9]+")
WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
KATAKANA_RE = re.compile(r"[\u30A0-\u30FF]{2,}")
STOP_CAPS = {"I", "I'm", "I've", "I'd", "I'll"}
MONTHS = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
}
YEAR_RE = re.compile(r"^(19|20)\d{2}$")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _norm_tok(w: str) -> str:
    return _strip_accents(re.sub(r"'s$", "", w, flags=re.IGNORECASE)).lower()


def _light_stem(t: str) -> str:
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        base = t[:-3]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if t.endswith("ed") and len(t) > 4:
        base = t[:-2]
        if len(base) >= 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def _lexical_terms(text: str) -> list[str]:
    return [_light_stem(t) for t in TOKEN_RE.findall(text.lower())]


def _prefix_alias_match(a: str, b: str, allow_two_char: bool = False) -> bool:
    if a == b:
        return True
    min_len = 2 if allow_two_char else 3
    if len(a) >= min_len and len(b) >= min_len and a.isalpha() and b.isalpha():
        return b.startswith(a) or a.startswith(b)
    return False


def extract_identifiers(text: str, exclude_norm: set[str] | None = None, skip_dates: bool = False) -> list[str]:
    out = []
    for sent in re.split(r"[.!?。！？]\s*", text.strip()):
        words = WORD_RE.findall(sent)
        for idx, w in enumerate(words):
            if w in STOP_CAPS:
                continue
            has_code = any(c.isdigit() for c in w) or ("-" in w and any(c.isupper() for c in w))
            is_mid_cap = idx > 0 and w[0].isupper() and len(w) >= 2
            if is_mid_cap or has_code:
                clean = re.sub(r"'s$", "", w, flags=re.IGNORECASE)
                cn = _norm_tok(clean)
                if skip_dates and (cn in MONTHS or YEAR_RE.match(cn)):
                    continue
                if exclude_norm and any(_prefix_alias_match(cn, ex, allow_two_char=True) for ex in exclude_norm):
                    continue
                out.append(clean)
        out.extend(KATAKANA_RE.findall(sent))
    return out


def identifier_match_ratio(
    query: str,
    doc: str,
    exclude_norm: set[str] | None = None,
    skip_dates: bool = False,
    allow_two_char: bool = False,
) -> float:
    q_ids = extract_identifiers(query, exclude_norm=exclude_norm, skip_dates=skip_dates)
    if not q_ids:
        return 1.0
    d_words = WORD_RE.findall(doc)
    d_norm = set(_norm_tok(w) for w in d_words)
    d_norm.update(KATAKANA_RE.findall(doc))
    initials = "".join(w[0].upper() for w in d_words if w)
    hits = 0
    for qid in q_ids:
        qn = _norm_tok(qid)
        is_acr = 2 <= len(qid) <= 6 and qid.isupper() and qid.isalpha() and (qid in initials)
        if qn in d_norm or is_acr or any(_prefix_alias_match(qn, dn, allow_two_char=allow_two_char) for dn in d_norm):
            hits += 1
    return hits / len(q_ids)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _declarative_deixis(speaker: str, other_speaker: str | None, text: str) -> str | None:
    """Deterministic declarative deixis normalization phi_decl(u):
    1. Drop interrogative sentences ending in '?' / '？' (questions don't assert facts).
    2. Strip leading vocative greetings addressed to the other speaker.
    3. Rewrite 1st-person pronouns -> speaker, 2nd-person pronouns -> other_speaker.
    """
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    decl = [s for s in sents if not (s.endswith("?") or s.endswith("？"))]
    if not decl:
        return None
    body = " ".join(decl)
    if other_speaker:
        body = re.sub(
            rf"^(?:hey|hi|hello|thanks|thank you|oh|yeah|yes|no|well|wow|aw|aww)[,!\s]+{re.escape(other_speaker)}[,!\s]*",
            "",
            body,
            flags=re.IGNORECASE,
        ).strip()
        if not body:
            return None

    # 1st-person -> speaker
    sp = speaker
    body = re.sub(r"\bI'm\b", f"{sp} is", body)
    body = re.sub(r"\bI've\b", f"{sp} has", body)
    body = re.sub(r"\bI'd\b", f"{sp} would", body)
    body = re.sub(r"\bI'll\b", f"{sp} will", body)
    body = re.sub(r"\b(my|mine)\b", f"{sp}'s", body, flags=re.IGNORECASE)
    body = re.sub(r"\b(I|me|myself)\b", sp, body)

    # 2nd-person -> other_speaker (for 2-party conversations)
    if other_speaker:
        os_ = other_speaker
        body = re.sub(r"\byou're\b", f"{os_} is", body, flags=re.IGNORECASE)
        body = re.sub(r"\byou've\b", f"{os_} has", body, flags=re.IGNORECASE)
        body = re.sub(r"\byou'd\b", f"{os_} would", body, flags=re.IGNORECASE)
        body = re.sub(r"\byou'll\b", f"{os_} will", body, flags=re.IGNORECASE)
        body = re.sub(r"\b(your|yours)\b", f"{os_}'s", body, flags=re.IGNORECASE)
        body = re.sub(r"\b(you|yourself)\b", os_, body, flags=re.IGNORECASE)

    return f"{sp}: {body}"


class TBCRCore:
    """Unified TBCR-Core v3."""

    def __init__(
        self,
        device: str = "cuda:0",
        gamma_prev: float = 0.25,
        gamma_next: float = 0.15,
        tau_swap: float | None = -2.0,
        tau_alt: float = -1.0,
        tau_rel: float | None = -7.5,
        b_peaked: int = 500,
        b_flat: int = 780,
        k_peaked: int = 6,
        k_flat: int = 14,
        pool_size: int = 20,
    ):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.e5_tok = AutoTokenizer.from_pretrained("intfloat/e5-large-v2")
        self.e5_mod = AutoModel.from_pretrained("intfloat/e5-large-v2", dtype=dtype).to(self.device).eval()
        self.rr_tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-v2-m3")
        self.rr_mod = AutoModelForSequenceClassification.from_pretrained(
            "BAAI/bge-reranker-v2-m3", dtype=dtype
        ).to(self.device).eval()

        self.gamma_prev = gamma_prev
        self.gamma_next = gamma_next
        self.tau_swap = tau_swap
        self.tau_alt = tau_alt
        self.tau_rel = tau_rel
        self.b_peaked = b_peaked
        self.b_flat = b_flat
        self.k_peaked = k_peaked
        self.k_flat = k_flat
        self.pool_size = pool_size

        self.entries: list[dict[str, Any]] = []
        self._speakers: list[str] = []
        self._speaker_set: set[str] = set()
        self._dirty = True
        self._iso_embs: np.ndarray | None = None
        self._ctx_embs: np.ndarray | None = None
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._doc_lens: list[float] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 1.0

    def reset(self):
        self.entries.clear()
        self._speakers.clear()
        self._speaker_set.clear()
        self._dirty = True
        self._iso_embs = None
        self._ctx_embs = None
        self._postings.clear()
        self._doc_lens.clear()
        self._idf.clear()
        self._avgdl = 1.0

    def on_turn_complete(
        self,
        speaker: str,
        text: str,
        session_id: str | None = None,
        timestamp: str = "",
        meta: dict | None = None,
    ):
        """Hook 1: Archive a completed turn at user-turn boundary with bidirectional session links."""
        cur = f"[{timestamp}] {speaker}: {text}" if timestamp else f"{speaker}: {text}"
        prev_idx = None
        if session_id is not None and self.entries and self.entries[-1]["session_id"] == session_id:
            prev_idx = len(self.entries) - 1
            self.entries[prev_idx]["next_idx"] = len(self.entries)
        if speaker and speaker not in self._speaker_set:
            self._speaker_set.add(speaker)
            self._speakers.append(speaker)
        self.entries.append({
            "speaker": speaker,
            "text": text,
            "timestamp": timestamp,
            "raw": cur,
            "prev_idx": prev_idx,
            "next_idx": None,
            "session_id": session_id,
            "meta": meta or {},
        })
        self._dirty = True

    def _is_episodic(self, d: int) -> bool:
        e = self.entries[d]
        return (e["prev_idx"] is not None) or (e["next_idx"] is not None)

    def _encode(self, texts: list[str], prefix: str, batch_size: int = 256, max_length: int = 256) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = [prefix + t for t in texts[i:i + batch_size]]
                enc = self.e5_tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(self.device)
                hidden = self.e5_mod(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
                out.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)

    def _rerank_pairs(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        import torch

        if not pairs:
            return []
        scores: list[float] = []
        with torch.no_grad():
            for i in range(0, len(pairs), batch_size):
                sub = pairs[i:i + batch_size]
                qs = [p[0] for p in sub]
                ds = [p[1] for p in sub]
                enc = self.rr_tok(qs, ds, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
                scores.extend(self.rr_mod(**enc).logits.view(-1).float().cpu().tolist())
        return scores

    def _ensure_index(self):
        if not self._dirty or not self.entries:
            return
        raw_docs = [e["raw"] for e in self.entries]
        iso = self._encode(raw_docs, prefix="passage: ", batch_size=256, max_length=256)
        ctx = iso.copy()
        gp, gn = self.gamma_prev, self.gamma_next
        for i, e in enumerate(self.entries):
            p = e["prev_idx"]
            n = e["next_idx"]
            if p is not None or n is not None:
                w_p = gp if p is not None else 0.0
                w_n = gn if n is not None else 0.0
                w_c = 1.0 - w_p - w_n
                v = w_c * iso[i]
                if p is not None:
                    v = v + w_p * iso[p]
                if n is not None:
                    v = v + w_n * iso[n]
                norm = float(np.linalg.norm(v))
                ctx[i] = v / norm if norm > 1e-9 else iso[i]
        self._iso_embs = iso
        self._ctx_embs = ctx

        # Exchange-unit BM25 (prev + cur when linked, else raw) with light stemming
        self._postings = {}
        self._doc_lens = []
        for i, e in enumerate(self.entries):
            p = e["prev_idx"]
            doc_str = f"{self.entries[p]['raw']}\n{e['raw']}" if p is not None else e["raw"]
            toks = _lexical_terms(doc_str)
            self._doc_lens.append(float(len(toks)))
            for term, cnt in Counter(toks).items():
                self._postings.setdefault(term, []).append((i, cnt))
        n = len(self.entries)
        self._avgdl = sum(self._doc_lens) / max(1, n)
        self._idf = {t: math.log((n - len(pl) + 0.5) / (len(pl) + 0.5) + 1.0) for t, pl in self._postings.items()}
        self._dirty = False

    def _bm25_topk(self, terms: list[str], k: int = 30) -> list[int]:
        scores: dict[int, float] = {}
        for term in terms:
            pl = self._postings.get(term)
            if not pl:
                continue
            idf = self._idf[term]
            for d_id, tf in pl:
                dl = self._doc_lens[d_id]
                denom = tf + 1.5 * (0.25 + 0.75 * dl / self._avgdl)
                scores[d_id] = scores.get(d_id, 0.0) + idf * (tf * 2.5) / denom
        return [d for d, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]]

    def _detect_query_speakers(self, query: str) -> list[tuple[str, str]]:
        """Return list of (matched_base_token, canonical_speaker) mentioned in query."""
        if not self._speakers:
            return []
        q_words = WORD_RE.findall(query)
        sp_norm = [(s, _norm_tok(s)) for s in self._speakers if s]
        found: list[tuple[str, str]] = []
        seen_canon: set[str] = set()
        for w in q_words:
            base = re.sub(r"'s$", "", w, flags=re.IGNORECASE)
            if not base or not base[0].isupper():
                continue
            wn = _norm_tok(base)
            if len(wn) < 2:
                continue
            for canon, sn in sp_norm:
                if canon not in seen_canon and _prefix_alias_match(wn, sn, allow_two_char=True):
                    found.append((base, canon))
                    seen_canon.add(canon)
                    break
        return found

    def _replace_speaker_in_query(self, query: str, base_tok: str, new_speaker: str) -> str:
        """Replace speaker name while preserving possessive 's."""
        return re.sub(rf"\b{re.escape(base_tok)}(?='s\b|\b)", new_speaker, query, flags=re.IGNORECASE)

    def _approx_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * 1.35))

    def _format_grouped(self, turn_ids: list[int]) -> str:
        """Group consecutive turns sharing the same timestamp header to save tokens."""
        lines: list[str] = []
        last_ts = None
        for d in sorted(set(turn_ids)):
            e = self.entries[d]
            ts = e["timestamp"]
            if ts:
                if ts != last_ts:
                    lines.append(f"[{ts}] {e['speaker']}: {e['text']}")
                    last_ts = ts
                else:
                    lines.append(f"{e['speaker']}: {e['text']}")
            else:
                lines.append(e["raw"])
                last_ts = None
        return "\n".join(lines)

    def before_llm_request(
        self,
        messages: list[dict[str, Any]],
        query: str,
        top_k: int = 6,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Hook 2: Reconstruct past-turn context while keeping system prompt & current turn intact."""
        t0 = time.time()
        self._ensure_index()
        if not self.entries or self._ctx_embs is None or self._iso_embs is None:
            return messages, {"abstained": True, "latency_s": 0.0, "kept_ids": []}

        # Detect speakers in query for event query + Upgrade 4
        q_speakers = self._detect_query_speakers(query)
        q_ev = None
        if len(q_speakers) == 1:
            base_tok, _ = q_speakers[0]
            stripped = re.sub(rf"\b{re.escape(base_tok)}(?:'s)?\b", "", query, flags=re.IGNORECASE)
            stripped = re.sub(r"\s+", " ", stripped).strip()
            if len(stripped.split()) >= 3:
                q_ev = stripped

        # Batch-encode query (+ optional event query)
        q_batch = [query, q_ev] if q_ev else [query]
        q_embs = self._encode(q_batch, prefix="query: ", batch_size=2, max_length=128)
        q_vec = q_embs[0]
        q_ev_vec = q_embs[1] if q_ev else None

        # Stage 1: Dense + BM25 + optional Event Dense -> Asymmetric RRF
        sims = self._ctx_embs @ q_vec
        k_d = min(30, len(self.entries))
        dt = np.argpartition(-sims, k_d - 1)[:k_d]
        dt = dt[np.argsort(-sims[dt])].tolist()

        q_terms = _lexical_terms(query)
        lt = self._bm25_topk(q_terms, k=30)

        ev_t: list[int] = []
        if q_ev_vec is not None:
            ev_sims = self._ctx_embs @ q_ev_vec
            k_e = min(20, len(self.entries))
            et = np.argpartition(-ev_sims, k_e - 1)[:k_e]
            ev_t = et[np.argsort(-ev_sims[et])].tolist()

        rrf: dict[int, float] = {}
        for r, d in enumerate(dt):
            rrf[d] = rrf.get(d, 0.0) + 1.5 / (60.0 + r + 1)
        for r, d in enumerate(lt):
            rrf[d] = rrf.get(d, 0.0) + 1.0 / (60.0 + r + 1)
        for r, d in enumerate(ev_t):
            rrf[d] = rrf.get(d, 0.0) + 0.6 / (60.0 + r + 1)

        rrf_ranked = [d for d, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]
        rrf_rank_map = {d: r for r, d in enumerate(rrf_ranked)}
        cands = rrf_ranked[:26]

        # Gram-Schmidt Orthogonal Residual Expansion (up to 10 new bridge candidates)
        if len(dt) >= 2:
            a1 = self._ctx_embs[dt[0]]
            a2 = self._ctx_embs[dt[1]]
            u1 = a1
            proj = a2 - float(np.dot(a2, u1)) * u1
            p_norm = float(np.linalg.norm(proj))
            q_perp = q_vec - float(np.dot(q_vec, u1)) * u1
            if p_norm > 1e-6:
                u2 = proj / p_norm
                q_perp = q_perp - float(np.dot(q_perp, u2)) * u2
            qp_norm = float(np.linalg.norm(q_perp))
            if qp_norm > 1e-6:
                q_perp = q_perp / qp_norm
                r_sims = self._ctx_embs @ q_perp
                k_r = min(15, len(self.entries))
                rt = np.argpartition(-r_sims, k_r - 1)[:k_r]
                rt = rt[np.argsort(-r_sims[rt])].tolist()
                cand_set = set(cands)
                added = 0
                for d in rt:
                    if d not in cand_set:
                        cands.append(d)
                        cand_set.add(d)
                        rrf_rank_map.setdefault(d, len(rrf_rank_map))
                        added += 1
                        if added >= 10:
                            break

        # Structural guard: check whether store is episodic
        episodic = any(self._is_episodic(d) for d in cands[:5])

        # --- Non-episodic fast path (WikiBigEdit T1 exact preservation) ---
        if not episodic:
            scs = self._rerank_pairs([(query, self.entries[d]["raw"]) for d in cands[:20]])
            scored = sorted(
                [(d, float(s), float(s) - 14.0 * (1.0 - identifier_match_ratio(query, self.entries[d]["raw"])))
                 for d, s in zip(cands[:20], scs)],
                key=lambda x: x[2],
                reverse=True,
            )
            best_d, best_raw, best_adj = scored[0]
            if best_adj < -3.0:
                return messages, {
                    "abstained": True,
                    "episodic": False,
                    "best_raw": best_raw,
                    "best_adj": best_adj,
                    "latency_s": time.time() - t0,
                    "kept_ids": [],
                }
            kept_ids = sorted(d for d, _, adj in scored[:top_k] if adj >= best_adj - 3.5)
            reconstructed = "\n".join(self.entries[d]["raw"] for d in kept_ids)
            sys_msgs = [m for m in messages if m.get("role") == "system"]
            current_msg = messages[-1] if messages and messages[-1].get("role") != "system" else {"role": "user", "content": query}
            new_messages = list(sys_msgs) + [
                {"role": "user", "content": f"Relevant past context:\n{reconstructed}"},
                current_msg,
            ]
            return new_messages, {
                "abstained": False,
                "episodic": False,
                "best_raw": best_raw,
                "best_adj": best_adj,
                "latency_s": time.time() - t0,
                "kept_ids": kept_ids,
                "kept_meta": [self.entries[d]["meta"] for d in kept_ids],
            }

        # --- Episodic path (TBCR-Core v3) ---
        # Upgrade 2a: Bidirectional window reranking (prev+cur, plus cur+next for short/question turns)
        rr_pairs: list[tuple[str, str]] = []
        rr_meta: list[tuple[int, str]] = []
        for d in cands:
            e = self.entries[d]
            p = e["prev_idx"]
            n = e["next_idx"]
            pc_txt = f"{self.entries[p]['raw']}\n{e['raw']}" if p is not None else e["raw"]
            rr_pairs.append((query, pc_txt))
            rr_meta.append((d, "pc"))
            if n is not None and (len(e["text"].split()) < 22 or e["text"].strip().endswith("?")):
                cn_txt = f"{e['raw']}\n{self.entries[n]['raw']}"
                rr_pairs.append((query, cn_txt))
                rr_meta.append((d, "cn"))

        rr_scs = self._rerank_pairs(rr_pairs)
        best_win_score: dict[int, tuple[float, str]] = {}
        for (d, wtype), sc in zip(rr_meta, rr_scs):
            prev_best = best_win_score.get(d)
            if prev_best is None or sc > prev_best[0]:
                best_win_score[d] = (float(sc), wtype)

        # Upgrade 2b: Safe episodic Soft ID Tie-Breaker (pen_epi = 2.0, local window [prev, cur, next])
        sp_norm_set = {_norm_tok(s) for s in self._speakers if s}
        scored: list[tuple[int, float, float, str]] = []
        for d in cands:
            raw_s, wtype = best_win_score[d]
            e = self.entries[d]
            parts = []
            if e["prev_idx"] is not None:
                parts.append(self.entries[e["prev_idx"]]["raw"])
            parts.append(e["raw"])
            if e["next_idx"] is not None:
                parts.append(self.entries[e["next_idx"]]["raw"])
            win_txt = "\n".join(parts)
            id_ratio = identifier_match_ratio(
                query, win_txt, exclude_norm=sp_norm_set, skip_dates=True, allow_two_char=True
            )
            adj = raw_s - 2.0 * (1.0 - id_ratio)
            scored.append((d, raw_s, adj, wtype))
        scored.sort(key=lambda x: x[2], reverse=True)

        best_d, best_raw, best_adj, _ = scored[0]

        # Upgrade 4: Declarative Deixis Normalization + Lambda_swap^canon
        lam_canon: float | None = None
        s_orig_star: float | None = None
        s_alt_star: float | None = None

        if len(q_speakers) == 1 and len(self._speakers) >= 2:
            base_tok, q_sp_canon = q_speakers[0]
            other_speakers = [s for s in self._speakers if s != q_sp_canon]
            # Verification pool: [prev, cur, next] of top-5 candidates + top-3 E5 for q_swap
            attr_ids: set[int] = set()
            for d, _, _, _ in scored[:5]:
                e = self.entries[d]
                attr_ids.add(d)
                if e["prev_idx"] is not None:
                    attr_ids.add(e["prev_idx"])
                if e["next_idx"] is not None:
                    attr_ids.add(e["next_idx"])

            q_swaps = [(osp, self._replace_speaker_in_query(query, base_tok, osp)) for osp in other_speakers]
            q_swaps = [(osp, qs) for osp, qs in q_swaps if qs != query]
            if q_swaps:
                sw_embs = self._encode([qs for _, qs in q_swaps], prefix="query: ", batch_size=len(q_swaps), max_length=128)
                for sw_vec in sw_embs:
                    sw_sims = self._ctx_embs @ sw_vec
                    k_sw = min(3, len(self.entries))
                    sw_top = np.argpartition(-sw_sims, k_sw - 1)[:k_sw]
                    for idx_sw in sw_top.tolist():
                        attr_ids.add(idx_sw)

                # Build declarative deixis normalized utterances
                decl_docs: list[str] = []
                for u_id in sorted(attr_ids):
                    eu = self.entries[u_id]
                    u_sp = eu["speaker"]
                    other_u = next((s for s in self._speakers if s != u_sp), None) if len(self._speakers) == 2 else None
                    phi = _declarative_deixis(u_sp, other_u, eu["text"])
                    if phi:
                        decl_docs.append(phi)

                if decl_docs:
                    eval_pairs: list[tuple[str, str]] = []
                    for doc in decl_docs:
                        eval_pairs.append((query, doc))
                    for _, qs in q_swaps:
                        for doc in decl_docs:
                            eval_pairs.append((qs, doc))
                    eval_scs = self._rerank_pairs(eval_pairs)
                    n_d = len(decl_docs)
                    s_orig_star = max(eval_scs[:n_d])
                    s_alt_star = max(eval_scs[n_d:])
                    lam_canon = float(s_orig_star - s_alt_star)

        # Dual Conformal Abstention Gate
        abstain_attr = (
            self.tau_swap is not None
            and lam_canon is not None
            and s_alt_star is not None
            and lam_canon < self.tau_swap
            and s_alt_star > self.tau_alt
        )
        abstain_rel = (self.tau_rel is not None and best_raw < self.tau_rel)
        if abstain_attr or abstain_rel:
            return messages, {
                "abstained": True,
                "abstain_reason": "attribution" if abstain_attr else "relevance",
                "episodic": True,
                "best_raw": best_raw,
                "best_adj": best_adj,
                "lam_canon": lam_canon,
                "s_alt_star": s_alt_star,
                "latency_s": time.time() - t0,
                "kept_ids": [],
            }

        # Upgrade 2c: Low-confidence RRF-CE rank fusion when best_adj < 0
        if best_adj < 0.0:
            ce_rank = {d: r for r, (d, _, _, _) in enumerate(scored)}
            scored.sort(
                key=lambda x: 1.0 / (30.0 + rrf_rank_map.get(x[0], 30)) + 1.2 / (30.0 + ce_rank[x[0]]),
                reverse=True,
            )

        # Upgrade 3: Score-Variance Adaptive Budget Packing + Session-Dispersed MMR
        s5 = scored[min(4, len(scored) - 1)][2]
        delta5 = best_adj - s5
        is_peaked = (delta5 >= 3.0) and (best_adj >= 2.0)
        b_max = self.b_peaked if is_peaked else self.b_flat
        k_max = self.k_peaked if is_peaked else self.k_flat
        margin = 4.5 if is_peaked else 7.0
        eta_sess = 0.0 if is_peaked else 0.35

        pool = [item for item in scored[: self.pool_size] if item[2] >= best_adj - margin]
        if not pool:
            pool = scored[:1]

        selected: list[tuple[int, str]] = []
        used_turns: set[int] = set()
        used_tokens = 0
        remaining = list(pool)

        while remaining and len(selected) < k_max:
            best_gain = -1e9
            best_item = None
            for item in remaining:
                d, _, adj, _ = item
                rel = _sigmoid(adj)
                red = 0.0
                if selected:
                    e_d = self._iso_embs[d]
                    max_sim = max(float(np.dot(e_d, self._iso_embs[j])) for j, _ in selected)
                    near_sess = 0.0
                    if eta_sess > 0.0:
                        sid_d = self.entries[d]["session_id"]
                        if any(self.entries[j]["session_id"] == sid_d and abs(d - j) <= 2 for j, _ in selected):
                            near_sess = eta_sess
                    red = max_sim + near_sess
                gain = rel - 0.35 * red
                if gain > best_gain:
                    best_gain = gain
                    best_item = item
            if best_item is None:
                break
            d_sel, _, _, w_sel = best_item
            remaining.remove(best_item)

            # Determine turns added by this selection
            add_ids = [d_sel]
            e_sel = self.entries[d_sel]
            if w_sel == "pc" and e_sel["prev_idx"] is not None:
                add_ids.append(e_sel["prev_idx"])
            elif w_sel == "cn" and e_sel["next_idx"] is not None:
                add_ids.append(e_sel["next_idx"])

            new_ids = [tid for tid in add_ids if tid not in used_turns]
            add_toks = sum(self._approx_tokens(self.entries[tid]["raw"]) for tid in new_ids)
            if selected and (used_tokens + add_toks > b_max):
                continue
            selected.append((d_sel, w_sel))
            used_turns.update(new_ids)
            used_tokens += add_toks

        kept_ids = sorted(d for d, _ in selected)
        reconstructed = self._format_grouped(list(used_turns))

        sys_msgs = [m for m in messages if m.get("role") == "system"]
        current_msg = messages[-1] if messages and messages[-1].get("role") != "system" else {"role": "user", "content": query}
        new_messages = list(sys_msgs) + [
            {"role": "user", "content": f"Relevant past context:\n{reconstructed}"},
            current_msg,
        ]
        return new_messages, {
            "abstained": False,
            "episodic": True,
            "best_raw": best_raw,
            "best_adj": best_adj,
            "lam_canon": lam_canon,
            "s_alt_star": s_alt_star,
            "latency_s": time.time() - t0,
            "kept_ids": kept_ids,
            "kept_meta": [self.entries[d]["meta"] for d in kept_ids],
        }
