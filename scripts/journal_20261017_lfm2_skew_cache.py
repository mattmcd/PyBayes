#!/usr/bin/env python3
"""
Okasaki Skew-Binary Tree KV Cache on LiquidAI/LFM2.5-1.2B-Instruct (v2).

Changes vs. the previous version:
  1. NIAH decode passes explicit `cache_position` / `position_ids`. The patched attention never writes to
     `past_key_values`, so `get_seq_length()` stayed 0: every decode token got RoPE position 0 and the
     ShortConv layers took their *prefill* branch, wiping their conv state. The prompt now uses the chat template.
  2. Attended-slot count is a real count (it used to be a [0, 1] fraction truncated to 0).
  3. Diagnostic modes on the same budget:
       baseline        exact causal attention (flat cache)
       local           sink + local window only (lower bound: what the tree must beat)
       oracle          sink + local + exact top-k middle tokens by true logits (upper bound for routing)
       oracle_summary  oracle + the remaining middle tokens collapsed into one summary slot
       skew            sink + local + skew-binary forest with bound-based best-first expansion
  4. Skew tree routing uses Quest-style per-dimension [k_min, k_max] boxes: sum_d max(q_d k_min_d, q_d k_max_d)
     is an upper bound on q.k for every key in a subtree, so best-first expansion converges to the exact top-k.
     The random-feature sketch is gone.
  5. Unexpanded subtrees are summarised with a second-order (Gaussian / log-normal) estimate built from monoid
     statistics (w, sum k, sum v, sum k k^T, sum v k^T) that merge by addition:
        log Z ~= log w + s q.mu_k + 1/2 s^2 q^T Sigma_k q,     v_hat ~= mu_v + s C_vk q
     No hand-tuned `alpha_mass`.
  6. Routing is per *query* head (each of the G query heads in a GQA group gets its own frontier).
  7. Non-tree modes are vectorised over the sequence (chunked), so baseline/local/oracle prefill is fast.
"""

from __future__ import annotations
import math
import time
import argparse
from typing import Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.lfm2.modeling_lfm2 import apply_rotary_pos_emb

MODES = ("baseline", "local", "oracle", "oracle_summary", "skew")
MODE_LABELS = {
    "baseline": "Baseline Flat KV O(M)",
    "local": "Sink + Local only",
    "oracle": "Oracle top-k",
    "oracle_summary": "Oracle top-k + rest summary",
    "skew": "Okasaki Skew-Binary O(log M)",
}
NEG_INF = float("-inf")


def sync_device(device: str):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def summary_slot(
    n: torch.Tensor,
    sum_a: torch.Tensor,
    sum_v: torch.Tensor,
    sum_a2: Optional[torch.Tensor] = None,
    sum_va: Optional[torch.Tensor] = None,
    var_clip: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Collapse `n` unattended tokens into one pseudo-token, given sums over those tokens of
    a = s * q.k (the logit), v, a^2 and v * a. With `sum_a2`/`sum_va` it is the second-order (Gaussian) estimate:
        logit = log n + E[a] + 1/2 Var[a]          (= log sum exp(a) for Gaussian a)
        value = E[v] + Cov(v, a)                   (= softmax-weighted mean of v for jointly Gaussian (a, v))
    Without them it is the first-order (mean) estimate. Returns logit [...] (-inf where n == 0) and value [..., D].
    """
    n_c = n.clamp(min=1.0)
    mu_a = sum_a / n_c
    mu_v = sum_v / n_c.unsqueeze(-1)
    logit = torch.log(n_c) + mu_a
    value = mu_v
    if sum_a2 is not None:
        var_a = (sum_a2 / n_c - mu_a * mu_a).clamp(min=0.0)
        if var_clip is not None:
            var_a = var_a.clamp(max=var_clip)
        logit = logit + 0.5 * var_a
        cov_va = sum_va / n_c.unsqueeze(-1) - mu_v * mu_a.unsqueeze(-1)
        value = mu_v + cov_va
    logit = logit.masked_fill(n <= 0, NEG_INF)
    return logit, value


def softmax_with_extra(
    logits: torch.Tensor, values: torch.Tensor, extra_logit: Optional[torch.Tensor], extra_value: Optional[torch.Tensor]
) -> torch.Tensor:
    """
    logits [..., T, M] (-inf = masked), values [B, H, M, D] shared over the G axis;
    optional one extra slot per query: extra_logit [..., T], extra_value [..., T, D].
    """
    if extra_logit is None:
        w = F.softmax(logits, dim=-1)
        return torch.einsum("bhgtm,bhmd->bhgtd", w, values)
    w = F.softmax(torch.cat([logits, extra_logit.unsqueeze(-1)], dim=-1), dim=-1)
    out = torch.einsum("bhgtm,bhmd->bhgtd", w[..., :-1], values)
    return out + w[..., -1:] * extra_value


# ============================================================================
# 1. Per-Head GPU Tensor Arena for Okasaki Skew-Binary Trees
# ============================================================================

class TensorArenaSkewKVCache:
    """
    Contiguous tensor arena implementing Okasaki's skew-binary random-access list.
    Each node holds one token plus (if internal) two children; its statistics cover its whole subtree and
    combine by (+, min, max), so a merge is O(1).  Slot 0 is the null node (weight 0).
    """

    def __init__(
        self,
        capacity: int,
        num_kv_heads: int,
        d_k: int,
        d_v: int,
        max_roots: int = 24,
        second_order: bool = True,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        self.H_kv = num_kv_heads
        self.D_k = d_k
        self.D_v = d_v
        self.R_max = max_roots
        self.second_order = second_order
        self.capacity = capacity
        self.device = device

        S = capacity + 1
        f32 = torch.float32
        self.k_tok = torch.zeros(S, num_kv_heads, d_k, device=device, dtype=dtype)
        self.v_tok = torch.zeros(S, num_kv_heads, d_v, device=device, dtype=dtype)
        self.k_min = torch.zeros(S, num_kv_heads, d_k, device=device, dtype=f32)
        self.k_max = torch.zeros(S, num_kv_heads, d_k, device=device, dtype=f32)
        self.k_sum = torch.zeros(S, num_kv_heads, d_k, device=device, dtype=f32)
        self.v_sum = torch.zeros(S, num_kv_heads, d_v, device=device, dtype=f32)
        if second_order:
            self.kk_sum = torch.zeros(S, num_kv_heads, d_k, d_k, device=device, dtype=f32)
            self.vk_sum = torch.zeros(S, num_kv_heads, d_v, d_k, device=device, dtype=f32)
        self.weight = torch.zeros(S, device=device, dtype=torch.int64)
        self.left_child = torch.zeros(S, device=device, dtype=torch.int64)
        self.right_child = torch.zeros(S, device=device, dtype=torch.int64)
        self.next_slot: int = 1

    def empty_roots(self, batch_size: int) -> torch.Tensor:
        return torch.zeros(batch_size, self.R_max, device=self.device, dtype=torch.int64)

    @property
    def is_empty(self) -> bool:
        return self.next_slot == 1

    @torch.no_grad()
    def insert(self, root_ids: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Skew-binary cons: k, v [B, H_kv, D]. Roots are ordered smallest first."""
        B = k.shape[0]
        if self.next_slot + B > self.capacity + 1:
            raise RuntimeError(f"Skew arena capacity {self.capacity} exceeded")
        new = torch.arange(self.next_slot, self.next_slot + B, device=k.device, dtype=torch.int64)
        self.next_slot += B

        k_f, v_f = k.float(), v.float()
        r0, r1 = root_ids[:, 0], root_ids[:, 1]
        w0, w1 = self.weight[r0], self.weight[r1]
        merge = (w0 > 0) & (w0 == w1)
        m3 = merge.view(B, 1, 1)
        m3f = m3.float()
        mi = merge.to(torch.int64)

        self.k_tok[new] = k
        self.v_tok[new] = v
        self.k_min[new] = torch.where(m3, torch.minimum(k_f, torch.minimum(self.k_min[r0], self.k_min[r1])), k_f)
        self.k_max[new] = torch.where(m3, torch.maximum(k_f, torch.maximum(self.k_max[r0], self.k_max[r1])), k_f)
        self.k_sum[new] = k_f + m3f * (self.k_sum[r0] + self.k_sum[r1])
        self.v_sum[new] = v_f + m3f * (self.v_sum[r0] + self.v_sum[r1])
        if self.second_order:
            m4f = m3f.unsqueeze(-1)
            kk = k_f.unsqueeze(-1) * k_f.unsqueeze(-2)
            vk = v_f.unsqueeze(-1) * k_f.unsqueeze(-2)
            self.kk_sum[new] = kk + m4f * (self.kk_sum[r0] + self.kk_sum[r1])
            self.vk_sum[new] = vk + m4f * (self.vk_sum[r0] + self.vk_sum[r1])

        self.weight[new] = 1 + mi * (w0 + w1)
        self.left_child[new] = mi * r0
        self.right_child[new] = mi * r1

        zeros_col = torch.zeros(B, 1, device=k.device, dtype=torch.int64)
        merged = torch.cat([new.unsqueeze(1), root_ids[:, 2:], zeros_col], dim=1)
        prepended = torch.cat([new.unsqueeze(1), root_ids[:, :-1]], dim=1)
        return torch.where(merge.unsqueeze(1), merged, prepended)

    @torch.no_grad()
    def search(
        self, root_ids: torch.Tensor, q_s: torch.Tensor, steps: int, width: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Best-first expansion of the forest by upper bound, independently per query head.
        q_s: [B, H_kv, G, D] (already multiplied by the softmax scaling).
        Each step expands the `width` unexpanded subtrees with the highest bound
        UB = sum_d max(q_d k_min_d, q_d k_max_d) >= max_{k in subtree} q.k.
        Returns active_ids [B, H_kv, G, S] and is_exact [B, H_kv, G, S]
        (True = node's own token attended exactly, False = whole subtree attended as one summary).
        """
        assert width <= self.R_max
        B, H, G, _ = q_s.shape
        R = self.R_max
        S = R + 2 * steps * width
        active = torch.zeros(B, H, G, S, device=q_s.device, dtype=torch.int64)
        active[..., :R] = root_ids.view(B, 1, 1, R)
        exact = self.weight[active] == 1
        h_idx = torch.arange(H, device=q_s.device).view(1, H, 1, 1)
        qq = q_s.unsqueeze(-2)  # [B, H, G, 1, D]

        for e in range(steps):
            cur = R + 2 * width * e
            ids = active[..., :cur]
            can = (ids > 0) & ~exact[..., :cur]
            if not bool(can.any()):
                break
            ub = torch.maximum(qq * self.k_min[ids, h_idx], qq * self.k_max[ids, h_idx]).sum(-1)
            ub = ub.masked_fill(~can, NEG_INF)
            top_ub, top_pos = ub.topk(width, dim=-1)                     # [B, H, G, width]
            ok = torch.isfinite(top_ub)
            chosen = ids.gather(-1, top_pos)
            exact.scatter_(-1, top_pos, exact.gather(-1, top_pos) | ok)
            zero = torch.zeros_like(chosen)
            l_id = torch.where(ok, self.left_child[chosen], zero)
            r_id = torch.where(ok, self.right_child[chosen], zero)
            children = torch.stack([l_id, r_id], dim=-1).flatten(-2)    # [B, H, G, 2*width]
            active[..., cur:cur + 2 * width] = children
            exact[..., cur:cur + 2 * width] = self.weight[children] == 1

        return active, exact


# ============================================================================
# 2. Drop-In Patch for Lfm2Attention
# ============================================================================

class Lfm2SkewBinaryAttentionPatch(nn.Module):
    """
    Wraps `Lfm2Attention`. Keeps a flat K/V buffer (used by baseline/local/oracle modes and for the exact
    sink + local window) and, in `skew` mode, a skew-binary arena holding every token that left the local window.
    Token classes for a query at position p:
        sink   : key < sink_window
        local  : p - local_window < key <= p
        middle : everything else that is causal (approximated)
    """

    def __init__(
        self,
        orig_attn: nn.Module,
        layer_idx: int,
        sink_window: int = 4,
        local_window: int = 64,
        expand_steps: int = 6,
        expand_width: int = 4,
        oracle_k: int = 24,
        summary: str = "gaussian",
        var_clip: Optional[float] = 8.0,
        query_chunk: int = 256,
    ):
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = layer_idx
        self.sink_window = sink_window
        self.local_window = local_window
        self.expand_steps = expand_steps
        self.expand_width = expand_width
        self.oracle_k = oracle_k
        self.summary = summary
        self.var_clip = var_clip
        self.query_chunk = query_chunk

        self.head_dim = orig_attn.head_dim
        self.num_heads = orig_attn.q_proj.out_features // self.head_dim
        self.num_kv_heads = orig_attn.k_proj.out_features // self.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.scaling = orig_attn.scaling

        p = next(orig_attn.parameters())
        self.device_, self.dtype_ = p.device, p.dtype
        self.mode: str = "baseline"
        self.arena: Optional[TensorArenaSkewKVCache] = None
        self.reset_state(batch_size=1, capacity=16)

    def reset_state(self, batch_size: int = 1, capacity: int = 2048):
        shape = (batch_size, self.num_kv_heads, capacity, self.head_dim)
        self.K = torch.zeros(shape, device=self.device_, dtype=self.dtype_)
        self.V = torch.zeros(shape, device=self.device_, dtype=self.dtype_)
        self.n_tokens: int = 0
        self.last_active_slots: torch.Tensor | float = 0.0
        if self.mode == "skew":
            self.arena = TensorArenaSkewKVCache(
                capacity=capacity,
                num_kv_heads=self.num_kv_heads,
                d_k=self.head_dim,
                d_v=self.head_dim,
                second_order=(self.summary == "gaussian"),
                device=self.device_,
                dtype=self.dtype_,
            )
            self.root_ids = self.arena.empty_roots(batch_size)
        else:
            self.arena = None
            self.root_ids = None

    @property
    def total_seen_tokens(self) -> int:
        return self.n_tokens

    def _project_and_rope(self, hidden_states, position_embeddings):
        B, T, _ = hidden_states.shape
        q = self.orig_attn.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim)
        k = self.orig_attn.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.orig_attn.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim)
        q = self.orig_attn.q_layernorm(q).transpose(1, 2)
        k = self.orig_attn.k_layernorm(k).transpose(1, 2)
        v = v.transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    # ---------------------------------------------------------------- vectorised modes
    def _attend_masked(self, q_s: torch.Tensor, p0: int) -> torch.Tensor:
        """q_s [B, H_kv, G, T, D] scaled queries at positions p0..p0+T-1; keys are K[:, :, :n_tokens]."""
        M = self.n_tokens
        dev = q_s.device
        Kf = self.K[:, :, :M].float()
        Vf = self.V[:, :, :M].float()
        kpos = torch.arange(M, device=dev)
        outs = []
        for t0 in range(0, q_s.shape[3], self.query_chunk):
            qc = q_s[:, :, :, t0:t0 + self.query_chunk]
            qpos = torch.arange(p0 + t0, p0 + t0 + qc.shape[3], device=dev)
            logits = torch.einsum("bhgtd,bhmd->bhgtm", qc, Kf)
            causal = kpos[None, :] <= qpos[:, None]                                  # [T, M]
            win = causal & ((kpos[None, :] < self.sink_window) | (qpos[:, None] - kpos[None, :] < self.local_window))
            mid = causal & ~win
            extra_l = extra_v = None
            if self.mode == "baseline":
                att = causal.expand_as(logits)
            elif self.mode == "local":
                att = win.expand_as(logits)
            else:
                k_top = min(self.oracle_k, M)
                top_idx = logits.masked_fill(~mid, NEG_INF).topk(k_top, dim=-1).indices
                sel = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, top_idx, True) & mid
                att = win | sel
                if self.mode == "oracle_summary" and self.summary != "none":
                    rest = (mid & ~sel).float()
                    ra = rest * logits
                    gauss = self.summary == "gaussian"
                    extra_l, extra_v = summary_slot(
                        n=rest.sum(-1),
                        sum_a=ra.sum(-1),
                        sum_v=torch.einsum("bhgtm,bhmd->bhgtd", rest, Vf),
                        sum_a2=(ra * logits).sum(-1) if gauss else None,
                        sum_va=torch.einsum("bhgtm,bhmd->bhgtd", ra, Vf) if gauss else None,
                        var_clip=self.var_clip,
                    )
            outs.append(softmax_with_extra(logits.masked_fill(~att, NEG_INF), Vf, extra_l, extra_v))
            n_att = att[..., -1, :].sum(-1).float().mean()
            if extra_l is not None:
                n_att = n_att + torch.isfinite(extra_l[..., -1]).float().mean()
            self.last_active_slots = n_att
        return torch.cat(outs, dim=3)

    # ---------------------------------------------------------------- skew-binary mode
    def _tree_slots(self, q_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """q_s [B, H_kv, G, D] -> logits [B, H_kv, G, S], values [B, H_kv, G, S, D], mean #used slots."""
        arena = self.arena
        ids, exact = arena.search(self.root_ids, q_s, self.expand_steps, self.expand_width)
        valid = ids > 0
        h_idx = torch.arange(self.num_kv_heads, device=q_s.device).view(1, -1, 1, 1)
        qq = q_s.unsqueeze(-2)
        k_tok = arena.k_tok[ids, h_idx].float()
        v_tok = arena.v_tok[ids, h_idx].float()
        a_tok = (qq * k_tok).sum(-1)

        if self.summary == "none":
            sum_l = torch.full_like(a_tok, NEG_INF)
            sum_v = torch.zeros_like(v_tok)
            used = valid & exact
        else:
            gauss = self.summary == "gaussian"
            sum_l, sum_v = summary_slot(
                n=arena.weight[ids].float(),
                sum_a=(qq * arena.k_sum[ids, h_idx]).sum(-1),
                sum_v=arena.v_sum[ids, h_idx],
                sum_a2=torch.einsum("bhgsde,bhgd,bhge->bhgs", arena.kk_sum[ids, h_idx], q_s, q_s) if gauss else None,
                sum_va=torch.einsum("bhgsvd,bhgd->bhgsv", arena.vk_sum[ids, h_idx], q_s) if gauss else None,
                var_clip=self.var_clip,
            )
            used = valid
        logits = torch.where(exact, a_tok, sum_l).masked_fill(~valid, NEG_INF)
        values = torch.where(exact.unsqueeze(-1), v_tok, sum_v)
        return logits, values, used.sum(-1).float().mean()

    def _attend_skew_step(self, q_s: torch.Tensor, pos: int) -> torch.Tensor:
        """q_s [B, H_kv, G, D] for the token at `pos` (its K/V already written to the flat buffer)."""
        ins = pos - self.local_window
        if ins >= self.sink_window:
            self.root_ids = self.arena.insert(self.root_ids, self.K[:, :, ins], self.V[:, :, ins])

        lo = max(self.sink_window, pos - self.local_window + 1)
        K_w = torch.cat([self.K[:, :, :min(self.sink_window, pos + 1)], self.K[:, :, lo:pos + 1]], dim=2).float()
        V_w = torch.cat([self.V[:, :, :min(self.sink_window, pos + 1)], self.V[:, :, lo:pos + 1]], dim=2).float()
        B, H, G, D = q_s.shape
        logits = torch.einsum("bhgd,bhwd->bhgw", q_s, K_w)
        values = V_w.unsqueeze(2).expand(B, H, G, -1, D)
        n_slots = torch.tensor(float(K_w.shape[2]), device=q_s.device)

        if not self.arena.is_empty:
            t_logits, t_values, t_used = self._tree_slots(q_s)
            logits = torch.cat([t_logits, logits], dim=-1)
            values = torch.cat([t_values, values], dim=3)
            n_slots = n_slots + t_used

        self.last_active_slots = n_slots
        w = F.softmax(logits, dim=-1)
        return (w.unsqueeze(-1) * values).sum(-2)

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[object] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, _ = hidden_states.shape
        q, k, v = self._project_and_rope(hidden_states, position_embeddings)
        p0 = self.n_tokens
        if p0 + T > self.K.shape[2]:
            raise RuntimeError(f"KV buffer capacity {self.K.shape[2]} exceeded; pass a larger capacity to reset_state")
        self.K[:, :, p0:p0 + T] = k
        self.V[:, :, p0:p0 + T] = v
        self.n_tokens = p0 + T

        H, G, D = self.num_kv_heads, self.num_kv_groups, self.head_dim
        q_s = q.float().view(B, H, G, T, D) * self.scaling
        if self.mode == "skew":
            out = torch.stack([self._attend_skew_step(q_s[:, :, :, t], p0 + t) for t in range(T)], dim=3)
        else:
            out = self._attend_masked(q_s, p0)

        attn_output = out.reshape(B, self.num_heads, T, D).transpose(1, 2).reshape(B, T, -1).to(hidden_states.dtype)
        return self.orig_attn.out_proj(attn_output), None


# ============================================================================
# 3. Benchmark Runners
# ============================================================================

def patch_lfm2_model(model: nn.Module, **patch_kwargs) -> List[Lfm2SkewBinaryAttentionPatch]:
    patched = []
    for idx, layer in enumerate(model.model.layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "q_proj"):
            patch = Lfm2SkewBinaryAttentionPatch(orig_attn=layer.self_attn, layer_idx=idx, **patch_kwargs)
            layer.self_attn = patch
            patched.append(patch)
    return patched


def set_cache_mode(patches: List[Lfm2SkewBinaryAttentionPatch], mode: str, batch_size: int, capacity: int):
    for p in patches:
        p.mode = mode
        p.reset_state(batch_size=batch_size, capacity=capacity)


def mean_active_slots(patches: List[Lfm2SkewBinaryAttentionPatch]) -> float:
    """Attended slots for the last query, averaged over query heads and patched layers."""
    return sum(float(p.last_active_slots) for p in patches) / len(patches)


@torch.no_grad()
def evaluate_perplexity(model, patches, input_ids: torch.Tensor, mode: str, device_str: str) -> Tuple[float, float, float]:
    set_cache_mode(patches, mode=mode, batch_size=input_ids.shape[0], capacity=input_ids.shape[1])
    sync_device(device_str)
    t0 = time.perf_counter()
    outputs = model(input_ids=input_ids, use_cache=False)
    sync_device(device_str)
    elapsed = time.perf_counter() - t0

    logits = outputs.logits[:, :-1, :].float()
    targets = input_ids[:, 1:]
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    return math.exp(loss.item()), mean_active_slots(patches), elapsed


def build_niah_ids(tokenizer, haystack_repeats: int, passkey: str, use_chat_template: bool) -> torch.Tensor:
    distractor_paragraphs = [
        "The Bank of England Monetary Policy Committee reviewed sterling liquidity facilities and gilt repo operations across clearing banks. ",
        "London Metal Exchange warehouse warrants for grade-A copper cathode showed seasonal drawdowns in Rotterdam and Singapore terminals. ",
        "Container freight spot rates along the Asia-Northern Europe corridor adjusted following winter schedule blank sailings and bunker fuel shifts. ",
        "Semiconductor wafer fab utilization rates for specialty analog nodes stabilized as industrial inventory correction cycles concluded. ",
    ]
    haystack_blocks = [distractor_paragraphs[i % len(distractor_paragraphs)] for i in range(haystack_repeats)]
    insert_pos = haystack_repeats // 4
    needle = f"\nCRITICAL SYSTEM NOTE: The secret vault authorization passkey is {passkey}. Remember that the passkey is {passkey}.\n"
    document = "".join(haystack_blocks[:insert_pos]) + needle + "".join(haystack_blocks[insert_pos:])
    question = "Question: What is the secret vault authorization passkey mentioned in the critical system note?"
    answer_prefix = "The secret vault authorization passkey is"

    if use_chat_template:
        messages = [{"role": "user", "content": document + "\n" + question}]
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False) + answer_prefix
        return tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    prompt = document + "\n" + question + "\nAnswer: " + answer_prefix
    return tokenizer(prompt, return_tensors="pt").input_ids


@torch.no_grad()
def run_niah_benchmark(
    model, tokenizer, patches, input_ids: torch.Tensor, mode: str, device_str: str, max_new_tokens: int = 10,
) -> Tuple[str, float]:
    """Prefill once (use_cache=True so the ShortConv layers keep their state), then greedy 1-token decode."""
    input_ids = input_ids.to(model.device)
    prompt_len = input_ids.shape[1]
    set_cache_mode(patches, mode=mode, batch_size=1, capacity=prompt_len + max_new_tokens)
    sync_device(device_str)

    out = model(input_ids=input_ids, use_cache=True)
    past_key_values = out.past_key_values
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    generated = [next_tok]
    slots = mean_active_slots(patches)  # slots used by the last prompt token

    # The patched attention layers never write to `past_key_values`, so its get_seq_length() stays 0.
    # Pass the position explicitly: RoPE needs it, and Lfm2ShortConv uses cache_position[0] > 0 to pick decode mode.
    pos = prompt_len
    for _ in range(max_new_tokens - 1):
        cp = torch.tensor([pos], device=model.device)
        out = model(
            input_ids=next_tok, past_key_values=past_key_values, use_cache=True,
            cache_position=cp, position_ids=cp.unsqueeze(0),
        )
        pos += 1
        past_key_values = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_tok)
        if next_tok.item() == tokenizer.eos_token_id:
            break
    sync_device(device_str)

    gen_ids = torch.cat(generated, dim=-1)
    return tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip(), slots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="LiquidAI/LFM2.5-1.2B-Instruct")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--sink_window", type=int, default=4)
    parser.add_argument("--local_window", type=int, default=64)
    parser.add_argument("--expand_steps", type=int, default=6, help="Best-first expansion rounds in the tree")
    parser.add_argument("--expand_width", type=int, default=4, help="Subtrees expanded per round")
    parser.add_argument("--oracle_k", type=int, default=None, help="Default: expand_steps * expand_width")
    parser.add_argument("--summary", choices=("gaussian", "mean", "none"), default="gaussian")
    parser.add_argument("--var_clip", type=float, default=8.0, help="Clip on Var[s q.k] in the Gaussian summary")
    parser.add_argument("--essay_repeats", type=int, default=2)
    parser.add_argument("--haystack_repeats", type=int, default=24)
    parser.add_argument("--no_chat_template", action="store_true")
    parser.add_argument("--skip_niah", action="store_true")
    args = parser.parse_args()
    oracle_k = args.oracle_k if args.oracle_k is not None else args.expand_steps * args.expand_width

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
    print(f"[*] Loading {args.model_id} on {device} ({dtype})...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype).to(device)
    model.eval()

    patches = patch_lfm2_model(
        model,
        sink_window=args.sink_window,
        local_window=args.local_window,
        expand_steps=args.expand_steps,
        expand_width=args.expand_width,
        oracle_k=oracle_k,
        summary=args.summary,
        var_clip=args.var_clip,
    )
    print(f"[*] Patched {len(patches)} Full-Attention (GQA) layers at indices: {[p.layer_idx for p in patches]}")
    print(f"[*] sink={args.sink_window} local={args.local_window} tree budget={args.expand_steps}x{args.expand_width} "
          f"expansions, oracle_k={oracle_k}, summary={args.summary}")

    diverse_essay = (
        "Chris Okasaki's monograph Purely Functional Data Structures demonstrated that immutable data structures "
        "do not need to sacrifice asymptotic efficiency when designed around numerical representations and lazy "
        "amortization. By modeling collections after binary, skew-binary, or redundant number systems, operations "
        "such as insertion and random-access lookup achieve logarithmic or worst-case constant complexity while "
        "preserving structural sharing across branched versions. "
        "In modern large language models, the autoregressive key-value cache acts as a non-parametric associative "
        "memory store whose capacity is governed by the signal-to-interference ratio of inner-product queries. "
        "Linear attention mechanisms collapse historical tokens into a fixed outer-product matrix, hitting a hard "
        "capacity ceiling proportional to the head dimension due to cross-talk noise. Softmax self-attention "
        "circumvents this wall by applying an exponential nonlinearity prior to value summation, separating high-similarity "
        "signals from background interference at the cost of a linear scan over all past tokens. "
        "Mechanistic interpretability research from Anthropic further reveals that multi-layer Transformers form "
        "induction circuits through K-composition and V-composition: an earlier previous-token head writes a prefix "
        "pointer into a dedicated subspace of the residual stream, enabling a downstream head to perform content-addressed "
        "retrieval when that prefix recurs hundreds of tokens later. "
        "From the perspective of compressed sensing, storing thousands of nearly orthogonal feature directions inside "
        "a lower-dimensional residual stream is an instance of sparse signal recovery over an incoherent dictionary "
        "satisfying the Restricted Isometry Property. Combining hierarchical skew-binary tree summaries with positive "
        "orthogonal random feature sketches allows each attention head to prune irrelevant historical subtrees in "
        "logarithmic time while unpacking the exact leaf containing a target induction pattern. "
    ) * args.essay_repeats  # the second copy tests long-range (induction) recall

    eval_ids = tokenizer(diverse_essay, return_tensors="pt").input_ids.to(device)
    M = eval_ids.shape[1]
    print(f"\n--- Benchmark 1: Long-Context Perplexity (Sequence Length M = {M} tokens) ---")
    for mode in args.modes:
        ppl, slots, dt = evaluate_perplexity(model, patches, eval_ids, mode=mode, device_str=device)
        print(f"{MODE_LABELS[mode]:<30} | PPL: {ppl:8.3f} | Attended KV Slots: {slots:6.1f} / {M} "
              f"({100.0 * slots / M:5.1f}%) | Time: {dt:6.2f}s")
        if mode == "skew":
            r_ids = patches[0].root_ids[0]
            root_weights = patches[0].arena.weight[r_ids[r_ids > 0]].tolist()
            print(f"{'':<30} | Root weights in layer {patches[0].layer_idx}: {root_weights} "
                  f"(+ {args.sink_window} sink + {args.local_window} local window)")
        if device == "mps":
            torch.mps.empty_cache()

    if args.skip_niah:
        return

    passkey = "9481-7723"
    niah_ids = build_niah_ids(tokenizer, args.haystack_repeats, passkey, use_chat_template=not args.no_chat_template)
    print(f"\n--- Benchmark 2: Needle-in-a-Haystack Passkey Retrieval (Target: '{passkey}') ---")
    print(f"Context Length: {niah_ids.shape[1]} tokens")
    for mode in args.modes:
        text, slots = run_niah_benchmark(model, tokenizer, patches, niah_ids, mode=mode, device_str=device)
        hit = "PASS" if passkey in text else "FAIL"
        print(f"{MODE_LABELS[mode]:<30} [Attended {slots:6.1f} slots] {hit} -> Output: {text!r}")
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
