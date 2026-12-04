"""H20-optimised sampler for the dual-hand UMI pi0.5 policy.

Drop-in replacement for PI0Pytorch.sample_actions on NVIDIA H20 for the served configuration
(both wrist cameras, masked base camera, N candidates sharing one observation, 10 Euler steps,
RTC off). The model math is unchanged; results differ from the eager sampler only by
floating-point accumulation order:

  * The prefix (SigLIP + Gemma-2B) is computed once instead of once per candidate, and its K/V
    is shared by the N candidates.
  * Prefix tokens that the eager sampler masks out are dropped: the all-black base camera and
    the prompt padding. Their keys get exactly zero softmax weight in the eager sampler and their
    outputs are never used; valid tokens keep their position ids. Only reduction lengths and GEMM
    row counts change.
  * SigLIP runs left+right packed as one batch-8 call (4 copies each), which selects the same
    cuBLAS/cuDNN kernels as the eager batch-10 call, so the image embeddings match it exactly.
  * The time conditioning, adaRMS modulations and suffix RoPE depend only on the step index or
    position, so they are computed once with the eager op sequence.
  * q|k|v and gate|up GEMMs are concatenated, and RoPE + K/V write, GeGLU, residual + RMSNorm and
    attention run as Triton kernels (umi_h20_triton) that keep eager's bf16 rounding points.
  * The whole sampler (image normalisation through the 10 denoise steps) replays as one CUDA graph
    per prompt length.
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F  # noqa: N812

import umi_h20_triton as K


def is_h20_name(device_name: str) -> bool:
    """True for an NVIDIA H20 ("NVIDIA H20", "NVIDIA H20 96GB"), False for H200/GH200 etc."""
    return re.search(r"\bH20\b(?!\d)", device_name) is not None


def _sinusoidal_f64(
    time_f32: torch.Tensor, dimension: int, min_period: float, max_period: float, device
) -> torch.Tensor:
    """Same ops as pi0_pytorch.create_sinusoidal_pos_embedding (float64 on CUDA)."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time_f32[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


class H20Sampler:
    """pi0.5 sampler for one observation and N noise candidates (see the module docstring)."""

    def __init__(self, model, *, n_samples: int = 10, num_steps: int = 10, siglip_copies: int = 4):
        assert model.pi05, "H20Sampler implements the pi0.5 path only"
        self.m = model
        self.N = n_samples
        self.num_steps = num_steps
        self.siglip_copies = siglip_copies
        self.pwe = model.paligemma_with_expert
        self.lm = self.pwe.paligemma.language_model
        self.expert = self.pwe.gemma_expert.model
        self.H = model.config.action_horizon
        self.device = next(model.parameters()).device
        vc = self.pwe.paligemma.config.vision_config
        self.image_tokens = (vc.image_size // vc.patch_size) ** 2
        self.eps_lm = self.lm.layers[0].input_layernorm.eps
        self.eps_ex = self.expert.layers[0].input_layernorm.eps
        self._precompute_time_conditioning()
        self._build_fused_weights()

    # ---------------------------------------------------------------- per-model constants
    @torch.no_grad()
    def _schedule(self):
        """The fp32 timestep sequence of the eager `while time >= -dt/2: ... time += dt` loop."""
        dev = self.device
        dt = torch.tensor(-1.0 / self.num_steps, dtype=torch.float32, device=dev)
        time = torch.tensor(1.0, dtype=torch.float32, device=dev)
        times = []
        while bool(time >= -dt / 2):
            times.append(time.clone())
            time += dt
        return dt, times

    @torch.no_grad()
    def _precompute_time_conditioning(self):
        """Time MLP output for every step at batch N with the eager op sequence (embed_suffix, pi05:
        sinusoid in f64 -> f32; time_mlp_in -> silu -> time_mlp_out -> silu), then every adaRMS
        modulation of the action expert: (1 + scale) fp32, shift fp32 and gate bf16, laid out
        [N, D] for the fused norm kernel."""
        m = self.m
        dt, times = self._schedule()
        conds = []
        for t in times:
            timestep = t.expand(self.N)
            te = _sinusoidal_f64(timestep, m.action_in_proj.out_features, 4e-3, 4.0, timestep.device)
            te = te.type(dtype=timestep.dtype)
            x = m.time_mlp_in(te)
            x = F.silu(x)
            x = m.time_mlp_out(x)
            conds.append(F.silu(x))
        ex = self.expert
        norms = []
        for layer in ex.layers:
            norms.append(layer.input_layernorm)
            norms.append(layer.post_attention_layernorm)
        norms.append(ex.norm)
        act_dtype = torch.bfloat16 if ex.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16 else torch.float32
        mods = []
        for c in conds:
            per_step = []
            for nrm in norms:
                mod = nrm.dense(c).unsqueeze(1)
                scale, shift, gate = torch.chunk(mod, 3, dim=-1)
                ops, sh, g = (1 + scale.to(torch.float32)), shift.to(torch.float32), gate.to(act_dtype)
                per_step.append(
                    (
                        ops.reshape(ops.shape[0], -1).contiguous(),
                        sh.reshape(sh.shape[0], -1).contiguous(),
                        g.reshape(g.shape[0], -1).contiguous(),
                    )
                )
            mods.append(per_step)
        self.dt = dt
        self.mods = mods

    @torch.no_grad()
    def _build_fused_weights(self):
        """Concatenated q|k|v and gate|up weights (same values; one GEMM each)."""

        def cat_qkv(layer):
            a = layer.self_attn
            return torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight], 0).contiguous()

        def cat_gu(layer):
            return torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], 0).contiguous()

        for L in list(self.expert.layers) + list(self.lm.layers):
            assert L.self_attn.q_proj.bias is None and L.mlp.gate_proj.bias is None
        self.w_qkv_expert = [cat_qkv(L) for L in self.expert.layers]
        self.w_gu_expert = [cat_gu(L) for L in self.expert.layers]
        self.w_qkv_prefix = [cat_qkv(L) for L in self.lm.layers]
        self.w_gu_prefix = [cat_gu(L) for L in self.lm.layers]

    @torch.no_grad()
    def _rope(self, position_ids):
        """cos/sin for the suffix positions; depends only on position ids and activation dtype."""
        ex = self.expert
        dt = torch.bfloat16 if ex.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16 else torch.float32
        dummy = torch.empty(position_ids.shape[0], position_ids.shape[1], 1, device=self.device, dtype=dt)
        return ex.rotary_emb(dummy, position_ids)

    # ---------------------------------------------------------------- primitives
    @staticmethod
    def _attention(q, k, v, scaling):
        """q [B,8,Lq,D], k/v [B,1,Lk,D] (MQA, all keys valid) -> [B,Lq,8*D]."""
        return K.mqa_attention_eager_rounding(q, k, v, scaling, block_m=64, block_n=32, num_warps=4, num_stages=3)

    # ---------------------------------------------------------------- prefix
    @torch.no_grad()
    def prefix_kv(self, img_l, img_r, tokens):
        """img_*: [1,3,224,224] fp32 in [-1,1]; tokens [1,n_lang] (valid prompt tokens only).
        Returns per-layer K (post-RoPE) and V of the trimmed prefix, each [1,1,P,D], and P."""
        pwe = self.pwe
        k = self.siglip_copies
        if k > 1:
            x = torch.cat([img_l.expand(k, -1, -1, -1), img_r.expand(k, -1, -1, -1)], 0).contiguous(
                memory_format=torch.channels_last
            )
            e = pwe.embed_image(x)
            el, er = e[0:1], e[k : k + 1]
        else:
            e = pwe.embed_image(torch.cat([img_l, img_r], 0))
            el, er = e[0:1], e[1:2]
        lang = pwe.embed_language_tokens(tokens)
        lang = lang * math.sqrt(lang.shape[-1])
        embs = torch.cat([el, er, lang], dim=1)
        P = embs.shape[1]
        lm = self.lm
        h = embs.to(torch.bfloat16).contiguous()
        cos, sin = lm.rotary_emb(h, torch.arange(P, device=self.device)[None])
        nh = lm.layers[0].self_attn.config.num_attention_heads
        D = lm.layers[0].self_attn.head_dim
        n_layers = len(lm.layers)
        keys, values = [], []
        hs, _ = K.ada_rms(h, eps=self.eps_lm, weight=lm.layers[0].input_layernorm.weight)
        for li, layer in enumerate(lm.layers):
            attn = layer.self_attn
            kb = torch.empty(1, 1, P, D, device=self.device, dtype=torch.bfloat16)
            vb = torch.empty_like(kb)
            q = K.rope_qkv(F.linear(hs, self.w_qkv_prefix[li]), cos, sin, kb, vb, 0, nh, D)
            keys.append(kb)
            values.append(vb)
            if li == n_layers - 1:
                break  # the last layer only contributes its K/V; its outputs are never used
            o = attn.o_proj(self._attention(q, kb, vb, attn.scaling))
            hs, h = K.ada_rms(None, eps=self.eps_lm, weight=layer.post_attention_layernorm.weight, residual=h, y=o)
            m = layer.mlp.down_proj(K.geglu(F.linear(hs, self.w_gu_prefix[li])))
            nxt = lm.layers[li + 1].input_layernorm.weight
            hs, h = K.ada_rms(None, eps=self.eps_lm, weight=nxt, residual=h, y=m)
        return keys, values, P

    # ---------------------------------------------------------------- denoise
    @torch.no_grad()
    def _expert_step(self, x_t, si, cos_sin, kbufs, vbufs, P):
        m = self.m
        ex = self.expert
        cos, sin = cos_sin
        H = x_t.shape[1]
        nh = ex.layers[0].self_attn.config.num_attention_heads
        D = ex.layers[0].self_attn.head_dim
        fm = self.mods[si]
        h = m.action_in_proj(x_t).to(torch.bfloat16).contiguous()
        ops, sh, g_in = fm[0]
        hs, _ = K.ada_rms(h, eps=self.eps_ex, one_plus_scale=ops, shift=sh, rows_per_cond=H)
        n_layers = len(ex.layers)
        for li, layer in enumerate(ex.layers):
            attn = layer.self_attn
            kb, vb = kbufs[li], vbufs[li]
            q = K.rope_qkv(F.linear(hs, self.w_qkv_expert[li]), cos, sin, kb, vb, P, nh, D)
            o = attn.o_proj(self._attention(q, kb, vb, attn.scaling))
            ops2, sh2, g_post = fm[2 * li + 1]
            hs, h = K.ada_rms(
                None, eps=self.eps_ex, one_plus_scale=ops2, shift=sh2, residual=h, y=o, gate=g_in, rows_per_cond=H
            )
            mlp_out = layer.mlp.down_proj(K.geglu(F.linear(hs, self.w_gu_expert[li])))
            ops3, sh3, g_next = fm[2 * (li + 1)] if li + 1 < n_layers else fm[-1]  # last: final norm
            hs, h = K.ada_rms(
                None,
                eps=self.eps_ex,
                one_plus_scale=ops3,
                shift=sh3,
                residual=h,
                y=mlp_out,
                gate=g_post,
                rows_per_cond=H,
            )
            g_in = g_next
        return m.action_out_proj(hs.to(torch.float32))

    @torch.no_grad()
    def sample(self, img_l, img_r, tokens, noise, kbufs, vbufs):
        """noise [N,H,32] fp32 -> actions [N,H,32] fp32. kbufs/vbufs: per-layer [N,1,>=P+H,D] bf16."""
        N, H = self.N, self.H
        keys, values, P = self.prefix_kv(img_l, img_r, tokens)
        for li in range(len(keys)):
            kbufs[li][:, :, :P].copy_(keys[li].expand(N, -1, -1, -1))
            vbufs[li][:, :, :P].copy_(values[li].expand(N, -1, -1, -1))
        pos = (P + torch.arange(H, device=self.device))[None].expand(N, -1)
        cos_sin = self._rope(pos)
        x_t = noise
        for si in range(len(self.mods)):
            v_t = self._expert_step(x_t, si, cos_sin, kbufs, vbufs, P)
            x_t = x_t + self.dt * v_t
        return x_t


class H20GraphRunner:
    """Replays H20Sampler as one CUDA graph per prompt length.

    The trimmed prefix length is image_tokens*2 + n_lang, where n_lang (valid prompt tokens)
    depends on the discretised state, so one graph is captured per n_lang (precapture() at startup,
    or lazily on first use, LRU-bounded). All graphs share the static input buffers, the K/V
    buffers (sized for the longest prefix) and one memory pool.
    """

    def __init__(self, model, *, n_samples: int = 10, num_steps: int = 10, max_graphs: int = 256):
        self.S = H20Sampler(model, n_samples=n_samples, num_steps=num_steps)
        self.N, self.H = n_samples, model.config.action_horizon
        self.T = model.config.max_token_len
        self.max_graphs = max_graphs
        self.graphs = {}
        self.order = []
        self.pool = None
        dev = self.S.device
        D = self.S.lm.layers[0].self_attn.head_dim
        p_max = 2 * self.S.image_tokens + self.T
        self.st = {
            "img_l": torch.zeros(224, 224, 3, dtype=torch.uint8, device=dev),
            "img_r": torch.zeros(224, 224, 3, dtype=torch.uint8, device=dev),
            "tokens": torch.zeros(self.T, dtype=torch.int64, device=dev),
            "noise": torch.zeros(n_samples, self.H, model.config.action_dim, dtype=torch.float32, device=dev),
        }
        n_layers = len(self.S.lm.layers)
        self.kbufs_full = [
            torch.empty(n_samples, 1, p_max + self.H, D, device=dev, dtype=torch.bfloat16) for _ in range(n_layers)
        ]
        self.vbufs_full = [torch.empty_like(b) for b in self.kbufs_full]

    @torch.no_grad()
    def _body(self, n_lang):
        st, S = self.st, self.S
        P = 2 * S.image_tokens + n_lang
        # same ops as Observation.from_dict on the uint8 images (batch 1)
        img = lambda u8: u8[None].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0  # noqa: E731
        kb = [b[:, :, : P + self.H] for b in self.kbufs_full]
        vb = [b[:, :, : P + self.H] for b in self.vbufs_full]
        return S.sample(img(st["img_l"]), img(st["img_r"]), st["tokens"][None, :n_lang], st["noise"], kb, vb)

    @torch.no_grad()
    def _capture(self, n_lang):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):  # warm up allocator, cuBLAS workspaces and Triton compilation
                self._body(n_lang)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(g, pool=self.pool):
            out = self._body(n_lang)
        return g, out

    @torch.no_grad()
    def precapture(self, n_lang_values):
        """Capture a graph for every prompt length the service can see, so no request pays the
        capture cost (~0.5 s). Inputs are dummies: a graph records shapes and addresses only."""
        dev = self.S.device
        noise = torch.zeros_like(self.st["noise"])
        toks = torch.zeros(self.T, dtype=torch.int64, device=dev)
        img = torch.zeros(224, 224, 3, dtype=torch.uint8, device=dev)
        for n in n_lang_values:
            if int(n) not in self.graphs:
                self.run(img, img, toks, noise, n_lang=int(n))
        torch.cuda.synchronize()
        return sorted(self.graphs)

    @torch.no_grad()
    def run(self, img_l_u8, img_r_u8, tokens, noise, n_lang: int):
        """img_*: uint8 [224,224,3]; tokens int64 [T] (valid tokens first); noise [N,H,32] fp32.
        Returns the graph's output buffer [N,H,32] fp32 (overwritten by the next run)."""
        st = self.st
        st["img_l"].copy_(img_l_u8, non_blocking=True)
        st["img_r"].copy_(img_r_u8, non_blocking=True)
        st["tokens"].copy_(tokens, non_blocking=True)
        st["noise"].copy_(noise, non_blocking=True)
        if n_lang not in self.graphs:
            if len(self.order) >= self.max_graphs:
                del self.graphs[self.order.pop(0)]
            self.graphs[n_lang] = self._capture(n_lang)
            self.order.append(n_lang)
        g, out = self.graphs[n_lang]
        g.replay()
        return out
