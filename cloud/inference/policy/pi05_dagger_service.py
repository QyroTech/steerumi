#!/usr/bin/env python3
"""HTTP policy service for dual-hand UMI pi05 inference.

Images are 224x224 RGB. State rows contain left/right xyz+xyzw poses and
absolute gripper distances; the time window is [previous, current].
Returned chunks have shape [N, H, 16]: one body-relative xyz+xyzw pose and
one absolute gripper distance per hand. Each step uses the current pose anchor.
Optional tracker extrinsics satisfy T_tracker = T_wrist @ C."""

from __future__ import annotations

import argparse
import dataclasses
import base64
import io
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

IMAGE_SIDE = 224
STATE_COLUMNS = 23
LAYOUT = "umi_dual_wrist_delta_gripper_16_v1"


class RequestError(ValueError):
    """Bad request content; reported as HTTP 422."""


def _quat_conj(q):
    return np.concatenate([-q[..., :3], q[..., 3:]], axis=-1)


def _quat_mul(a, b):
    av, aw = a[..., :3], a[..., 3:]
    bv, bw = b[..., :3], b[..., 3:]
    v = aw * bv + bw * av + np.cross(av, bv)
    w = aw * bw - np.sum(av * bv, axis=-1, keepdims=True)
    return np.concatenate([v, w], axis=-1)


def _quat_rotate(q, v):
    t = 2.0 * np.cross(q[..., :3], v)
    return v + q[..., 3:] * t + np.cross(q[..., :3], t)


def body_delta(anchor7, poses7):
    """(7,), (H,7) absolute xyz+xyzw -> (H,7) delta in the anchor body frame."""
    aq = anchor7[3:7] / np.linalg.norm(anchor7[3:7])
    inv = _quat_conj(aq)
    xyz = _quat_rotate(np.broadcast_to(inv, poses7[:, 3:7].shape), poses7[:, :3] - anchor7[:3])
    q = _quat_mul(np.broadcast_to(inv, poses7[:, 3:7].shape), poses7[:, 3:7])
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    q[q[:, 3] < 0] *= -1.0
    return np.concatenate([xyz, q], axis=-1)


def _mat2quat_xyzw_vec(matrix, unit):
    """Vectorised umi_decode.matrix_to_quat_xyzw, bit-identical to the per-row loop.

    NumPy 1.26 promotion rules reproduced op by op: float32 matrix entries combined with Python
    floats / float64 give float64, so every `s` and quotient is float64 and is rounded to float32
    when stored into the float32 q buffer; float32 differences/sums of entries stay float32.
    Branch selection (trace > 0, else first argmax of the diagonal) matches the loop.
    """
    m = np.asarray(matrix, dtype=np.float32)
    f64 = np.float64
    tr = np.trace(m, axis1=-2, axis2=-1)
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        s0 = np.sqrt(tr.astype(f64) + 1.0) * 2.0
        qa = np.stack(
            [(m21 - m12).astype(f64) / s0, (m02 - m20).astype(f64) / s0, (m10 - m01).astype(f64) / s0, 0.25 * s0],
            axis=-1,
        )
        s1 = np.sqrt(((1.0 + m00.astype(f64)) - m11.astype(f64)) - m22.astype(f64)) * 2.0
        qb = np.stack(
            [0.25 * s1, (m01 + m10).astype(f64) / s1, (m02 + m20).astype(f64) / s1, (m21 - m12).astype(f64) / s1],
            axis=-1,
        )
        s2 = np.sqrt(((1.0 + m11.astype(f64)) - m00.astype(f64)) - m22.astype(f64)) * 2.0
        qc = np.stack(
            [(m01 + m10).astype(f64) / s2, 0.25 * s2, (m12 + m21).astype(f64) / s2, (m02 - m20).astype(f64) / s2],
            axis=-1,
        )
        s3 = np.sqrt(((1.0 + m22.astype(f64)) - m00.astype(f64)) - m11.astype(f64)) * 2.0
        qd = np.stack(
            [(m02 + m20).astype(f64) / s3, (m12 + m21).astype(f64) / s3, 0.25 * s3, (m10 - m01).astype(f64) / s3],
            axis=-1,
        )
    axis = np.argmax(np.stack([m00, m11, m22], axis=-1), axis=-1)
    q = np.where(
        (tr > 0)[..., None], qa, np.where((axis == 0)[..., None], qb, np.where((axis == 1)[..., None], qc, qd))
    )
    q = unit(q.astype(np.float32))
    q = np.where(q[..., 3:4] < 0, -q, q)
    return q.astype(np.float32)


def decode_chunks_vectorized(actions, eef_model, eef_anchor, q01, q99, umi_decode):
    """Batched form of the per-sample output tail in Pi05Backend.infer (quantile Unnormalize ->
    UmiOutputs(20) -> decode_actions_to_world(rot6d) -> body_delta), bit-identical to it
    (verified on randomised inputs covering all quaternion branches and tracker extrinsics).
    actions: [N, H, 32] float32 normalised model output. Returns (chunks [N,H,16] f64, rel20)."""
    dim = q01.shape[-1]
    x = actions
    un = np.concatenate([(x[..., :dim] + 1.0) / 2.0 * (q99 - q01 + 1e-6) + q01, x[..., dim:]], axis=-1)
    rel20 = np.asarray(un[..., :20], dtype=np.float32)
    n, h = rel20.shape[:2]
    out = np.empty((n, h, 16), np.float64)
    for hand, (c0, c1) in ((0, (0, 10)), (1, (10, 20))):
        a = rel20[..., c0:c1]
        current = umi_decode.pose_xyzw_to_matrix(np.asarray(eef_model[1, hand], np.float32))
        rel = np.broadcast_to(np.eye(4, dtype=np.float32), (n, h, 4, 4)).copy()
        rel[..., :3, 3] = a[..., 0:3]
        rel[..., :3, :3] = umi_decode.rot6d_to_matrix(a[..., 3:9])
        world = np.stack([np.einsum("ij,njk->nik", current, rel[i]) for i in range(n)])
        pos = world[..., :3, 3].astype(np.float32)
        quat = _mat2quat_xyzw_vec(world[..., :3, :3], umi_decode._unit)  # noqa: SLF001
        g = a[..., 9].astype(np.float32)
        absolute = np.concatenate([pos, quat], axis=-1).astype(np.float64)
        anchor7 = np.asarray(eef_anchor[1, hand], np.float64)
        aq = anchor7[3:7] / np.linalg.norm(anchor7[3:7])
        inv = np.broadcast_to(_quat_conj(aq), absolute[..., 3:7].shape)
        xyz = _quat_rotate(inv, absolute[..., :3] - anchor7[:3])
        q = _quat_mul(inv, absolute[..., 3:7])
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        q[q[..., 3] < 0] *= -1.0
        out[..., hand * 8 : hand * 8 + 3] = xyz
        out[..., hand * 8 + 3 : hand * 8 + 7] = q
        out[..., hand * 8 + 7] = g.astype(np.float64)
    return out, rel20


def load_tracker_extrinsic(path):
    """JSON {left|right: {rot_xyzw, t_m}} -> {hand_index: (q_inv, t_inv)} for T @ C^-1."""
    spec = json.loads(Path(path).read_text())
    out = {}
    for hand, key in ((0, "left"), (1, "right")):
        q = np.asarray(spec[key]["rot_xyzw"], np.float64)
        t = np.asarray(spec[key]["t_m"], np.float64)
        if q.shape != (4,) or t.shape != (3,) or not (np.isfinite(q).all() and np.isfinite(t).all()):
            raise SystemExit(f"bad tracker extrinsic for {key} in {path}")
        q_inv = _quat_conj(q / np.linalg.norm(q))
        out[hand] = (q_inv, -_quat_rotate(q_inv, t))
    return out


def compose_fixed(poses7, q, t):
    """(..., 7) xyz+xyzw right-composed with a fixed transform (q, t): pose @ T."""
    poses7 = np.asarray(poses7, np.float64)
    pq = poses7[..., 3:7] / np.linalg.norm(poses7[..., 3:7], axis=-1, keepdims=True)
    xyz = poses7[..., :3] + _quat_rotate(pq, np.broadcast_to(t, poses7[..., :3].shape))
    quat = _quat_mul(pq, np.broadcast_to(q, pq.shape))
    return np.concatenate([xyz, quat / np.linalg.norm(quat, axis=-1, keepdims=True)], axis=-1)


def decode_image(item, raw: bool):
    data = base64.b64decode(item, validate=True)
    if raw:
        if len(data) != IMAGE_SIDE * IMAGE_SIDE * 3:
            raise RequestError("rgb8 image must be 224x224x3 bytes")
        return np.frombuffer(data, dtype=np.uint8).reshape(IMAGE_SIDE, IMAGE_SIDE, 3).copy()
    from PIL import Image

    image = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    if image.shape != (IMAGE_SIDE, IMAGE_SIDE, 3):
        raise RequestError(f"decoded image must be 224x224 RGB, got {image.shape}")
    return image


def state_window(rows):
    """[prev,cur] 23-column rows -> eef (2,2,7) [time][hand], gripper (2,2)."""
    rows = np.asarray(rows, dtype=np.float64)
    if rows.shape != (2, STATE_COLUMNS) or not np.isfinite(rows).all():
        raise RequestError("policy_state_raw must be two finite 23-column rows [previous, current]")
    eef = np.stack([rows[:, 7:14], rows[:, 14:21]], axis=1)
    norms = np.linalg.norm(eef[..., 3:7], axis=-1, keepdims=True)
    if (norms < 1e-8).any():
        raise RequestError("policy_state_raw contains a zero quaternion")
    eef[..., 3:7] /= norms
    grip = rows[:, 21:23]
    if ((grip < 0) | (grip > 118)).any():
        raise RequestError("gripper real_distance must be within 0..118")
    return eef.astype(np.float32), grip.astype(np.float32)


class Pi05Backend:
    """Loads UmiPi05DualServer once; runs N-sample batched inference."""

    def __init__(self, args):
        sys.path.insert(0, str(Path(args.umi_inference_dir).resolve()))
        import umi_pi05_dual_server as dual

        self.server = dual.UmiPi05DualServer(
            checkpoint_dir=args.checkpoint_dir,
            config=args.config,
            openpi_root=args.openpi_root,
            norm_stats=args.norm_stats,
            device=args.device,
            num_denoise_steps=args.num_denoise_steps,
            prompt=args.prompt,
            upsample=1,
        )
        self.dual = dual
        self.policy = self.server.policy
        from openpi import transforms as openpi_transforms

        base_transforms = self.policy._input_transform.transforms
        assert sum(isinstance(t, openpi_transforms.StateDropout) for t in base_transforms) == 1
        self.no_state_input_transform = openpi_transforms.compose(
            [
                dataclasses.replace(t, prob=1.0) if isinstance(t, openpi_transforms.StateDropout) else t
                for t in base_transforms
            ]
        )
        self.device = args.device
        self.config = args.config
        self.checkpoint = str(Path(args.checkpoint_dir).resolve())
        self.model_name = args.model_name
        self.horizon = int(self.server.horizon)
        self.tracker_extrinsic = load_tracker_extrinsic(args.tracker_extrinsic) if args.tracker_extrinsic else None
        self.vec_decode = self._vector_decode_params()
        self.h20_runner, self.h20_mode = self._make_h20_runner(args)

    def _vector_decode_params(self):
        """q01/q99 for the batched decode when the output chain is exactly
        [Unnormalize(quantile, actions+state), UmiOutputs(20)] and rotation is rot6d; else None
        (the per-sample loop is used). VEC_DECODE=0 forces the loop."""
        if os.environ.get("VEC_DECODE", "1") == "0" or self.server.rotation_repr != "rot6d":
            return None
        chain = list(self.policy._output_transform.transforms)
        names = [type(t).__name__ for t in chain]
        if names != ["Unnormalize", "UmiOutputs"]:
            print(f"[info] vectorised decode off: output chain {names}", flush=True)
            return None
        un, umi = chain
        if not un.use_quantiles or getattr(umi, "action_dim", None) != 20 or "actions" not in un.norm_stats:
            return None
        st = un.norm_stats["actions"]
        return np.asarray(st.q01), np.asarray(st.q99)

    def _make_h20_runner(self, args):
        """On an NVIDIA H20, run the sampler through umi_h20_sampler (same math as the eager
        sampler; results differ only by floating-point accumulation order).

        H20_OPT=approx : H20 sampler (default)
        H20_OPT=off    : eager baseline sampler
        Other GPUs and unsupported configurations always use the eager sampler.
        """
        import torch

        mode = os.environ.get("H20_OPT", "approx").strip().lower()
        if mode not in ("approx", "", "off", "0", "none"):
            raise SystemExit(f"unknown H20_OPT={mode!r} (approx|off)")
        name = torch.cuda.get_device_name(torch.device(args.device))
        if mode != "approx":
            print(f"[info] H20 optimisation off (device={name!r}, H20_OPT={mode!r})", flush=True)
            return None, "off"
        try:
            import umi_h20_sampler as h20  # next to umi_pi05_dual_server (--umi-inference-dir)
        except ImportError as exc:
            print(f"[warn] H20 optimisation unavailable ({exc}); using the baseline sampler", flush=True)
            return None, "off"
        if not h20.is_h20_name(name):
            print(f"[info] H20 optimisation off (device={name!r})", flush=True)
            return None, "off"
        model = self.policy._model
        n = args.n_samples
        if self.server.base_image_key is not None:
            print("[warn] H20 path assumes a masked base camera; config has one -> baseline sampler", flush=True)
            return None, "off"
        # both wrist cameras must be real inputs of this config (the runners treat them as valid)
        if not self._config_has_both_wrists():
            print("[warn] H20 path needs both wrist cameras in the config -> baseline sampler", flush=True)
            return None, "off"
        if int(args.num_denoise_steps) != 10 or getattr(model.config, "rtc_action_conditioning", False):
            print("[warn] H20 path is tuned for 10 denoise steps without RTC; using the baseline sampler", flush=True)
            return None, "off"
        if n != 10:
            # kernel-selection equivalences (SigLIP batch 8 vs batch N) were established for N = 10
            print(f"[warn] H20 path is validated for N_SAMPLES=10 (got {n}) -> baseline sampler", flush=True)
            return None, "off"
        dev = torch.device(args.device)
        with torch.cuda.device(dev):  # Triton launches and graph capture use the current device
            runner = h20.H20GraphRunner(model, n_samples=n, num_steps=10)
            # The trimmed prefix length depends on the number of prompt tokens, which varies with
            # the discretised state. Pre-capture one graph per possible length for the fixed prompt.
            lo, hi = self._prompt_token_range(args.prompt)
            if args.prompt_mode == "fixed" and lo is not None:
                t0 = time.monotonic()
                lengths = list(range(lo, hi + 1)) + [self._no_state_prompt_len]
                got = runner.precapture(lengths)
                print(
                    f"[info] H20: pre-captured {len(got)} graphs for prompt lengths {lo}..{hi} "
                    f"in {time.monotonic() - t0:.1f}s",
                    flush=True,
                )
            else:
                print("[warn] H20: prompt varies per session; graphs are captured on first use", flush=True)
        print(f"[info] H20 optimisation on: mode={mode} device={name!r}", flush=True)
        return runner, mode

    def _config_has_both_wrists(self):
        """True when the training config provides both wrist cameras (UmiInputs then marks
        left/right image masks True). UmiPi05DualServer substitutes default keys for missing
        cameras, so the raw config is consulted."""
        from openpi.training import config as _config

        try:
            d = _config.get_config(self.config).data
        except Exception:  # noqa: BLE001
            return False
        return bool(getattr(d, "left_wrist_image_key", None)) and bool(getattr(d, "right_wrist_image_key", None))

    @staticmethod
    def _masks_ok_for_h20(inputs):
        m = inputs["image_mask"]
        return (
            (not bool(np.asarray(m["base_0_rgb"])))
            and bool(np.asarray(m["left_wrist_0_rgb"]))
            and bool(np.asarray(m["right_wrist_0_rgb"]))
        )

    def _prompt_token_range(self, prompt):
        """(min, max) number of valid prompt tokens for `prompt` over all discretised states.

        Each of the state values maps to a bin in -1..255; the shortest and longest encodings come
        from filling every slot with the shortest / longest-encoding bin (measured: -1 and 100 for
        the UMI prompt; exhaustive single-bin scan below keeps this generic)."""
        from openpi import transforms as T

        tok = next((t for t in self.policy._input_transform.transforms if isinstance(t, T.TokenizePrompt)), None)
        if tok is None:
            return None, None
        sp = tok.tokenizer._tokenizer  # noqa: SLF001
        norm = next((t for t in self.policy._input_transform.transforms if isinstance(t, T.Normalize)), None)
        if norm is None or "state" not in norm.norm_stats:
            return None, None
        # number of discretised state values in the prompt = state dim before padding
        n_state = int(np.asarray(norm.norm_stats["state"].q01).shape[-1])
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")

        def n_tok(v):
            s = " ".join([str(v)] * n_state)
            return len(sp.encode(f"Task: {cleaned}, State: {s};\nAction: ", add_bos=True))

        # each value is its own space-separated piece, so the length is additive over values and the
        # extremes are reached by single-value fills
        lens = [n_tok(v) for v in range(-1, 256)]
        self._no_state_prompt_len = len(sp.encode(f"Task: {cleaned};\nAction: ", add_bos=True))
        return min(lens), max(lens)

    def h20_runner_n(self):
        return self.h20_runner.N

    def _infer_h20(self, inputs, n_samples):
        """Model call through the H20 graph runner. Inputs are the transformed (unbatched) numpy
        leaves; noise is drawn exactly like PI0Pytorch.sample_noise (torch.normal, fp32, on device).
        Valid prompt tokens come first (TokenizePrompt pads at the end)."""
        import torch

        dev = torch.device(self.policy._pytorch_device)
        img = inputs["image"]
        model = self.policy._model
        started = time.monotonic()
        with torch.inference_mode(), torch.cuda.device(dev):
            img_l = torch.from_numpy(np.ascontiguousarray(img["left_wrist_0_rgb"])).to(dev, non_blocking=True)
            img_r = torch.from_numpy(np.ascontiguousarray(img["right_wrist_0_rgb"])).to(dev, non_blocking=True)
            tokens = torch.from_numpy(np.asarray(inputs["tokenized_prompt"])).to(dev, non_blocking=True)
            n_lang = int(np.asarray(inputs["tokenized_prompt_mask"]).sum())
            noise = model.sample_noise((n_samples, model.config.action_horizon, model.config.action_dim), dev)
            out = self.h20_runner.run(img_l, img_r, tokens, noise, n_lang=n_lang)
            actions = out.float().cpu().numpy()
        torch.cuda.synchronize()
        model_ms = (time.monotonic() - started) * 1000
        return actions, model_ms

    def infer(self, image_left, image_right, image_base, eef, grip, prompt, n_samples, no_state=False):
        import jax
        import torch
        from openpi.models import model as _model

        eef_model = eef
        if self.tracker_extrinsic is not None:  # tracker -> training wrist frame G
            eef_model = eef.copy()
            for hand, (q, t) in self.tracker_extrinsic.items():
                eef_model[:, hand] = compose_fixed(eef[:, hand], q, t).astype(eef.dtype)
        obs = {
            "observation.state.eef_pose": eef_model,
            "observation.state.gripper_width": grip,
            self.server.left_image_key: image_left,
            self.server.right_image_key: image_right,
            "prompt": prompt,
        }
        if self.server.base_image_key is not None:
            if image_base is None:
                raise RequestError("this config needs the pico head image")
            obs[self.server.base_image_key] = image_base
        policy = self.policy
        transform = self.no_state_input_transform if no_state else policy._input_transform
        inputs = transform(jax.tree.map(lambda x: x, obs))
        if self.h20_runner is not None and n_samples == self.h20_runner_n() and self._masks_ok_for_h20(inputs):
            actions, model_ms = self._infer_h20(inputs, n_samples)
            # same per-sample state rows as the baseline path (float64 -> float32, identical values)
            state = np.broadcast_to(
                np.asarray(inputs["state"], dtype=np.float64).astype(np.float32),
                (n_samples, *np.shape(inputs["state"])),
            )
        else:
            inputs = jax.tree.map(
                lambda x: torch.from_numpy(np.array(x))
                .to(policy._pytorch_device)[None, ...]
                .expand(n_samples, *np.shape(x))
                .contiguous(),
                inputs,
            )
            observation = _model.Observation.from_dict(inputs)
            started = time.monotonic()
            with torch.inference_mode():
                actions = policy._sample_actions(policy._pytorch_device, observation, **policy._sample_kwargs)
            torch.cuda.synchronize()
            model_ms = (time.monotonic() - started) * 1000
            actions = actions.detach().float().cpu().numpy()
            state = inputs["state"].detach().float().cpu().numpy()
        if self.vec_decode is not None:
            q01, q99 = self.vec_decode
            chunks, raw = decode_chunks_vectorized(actions, eef_model, eef, q01, q99, self.dual.umi_decode)
            if chunks.shape != (n_samples, self.horizon, 16) or not np.isfinite(chunks).all():
                raise RuntimeError(f"bad decoded chunks {chunks.shape}")
            return chunks, raw, model_ms
        chunks, raw = [], []
        for i in range(n_samples):
            out = policy._output_transform({"state": state[i], "actions": actions[i]})
            rel20 = np.asarray(out["actions"], dtype=np.float32)
            per_hand = []
            for hand, (c0, c1) in ((0, (0, 10)), (1, (10, 20))):
                anchor = eef[1, hand]
                pos, quat, g = self.dual.umi_decode.decode_actions_to_world(
                    eef_model[1, hand], rel20[:, c0:c1], self.server.rotation_repr, eef_extrinsic=None
                )
                absolute = np.concatenate([pos, quat], axis=-1).astype(np.float64)
                delta = body_delta(anchor.astype(np.float64), absolute)
                per_hand.append(np.concatenate([delta, np.asarray(g, np.float64)[:, None]], axis=-1))
            chunk = np.concatenate(per_hand, axis=-1)
            if chunk.shape != (self.horizon, 16) or not np.isfinite(chunk).all():
                raise RuntimeError(f"bad decoded chunk {chunk.shape}")
            chunks.append(chunk)
            raw.append(rel20)
        return np.stack(chunks), np.stack(raw), model_ms


class DummyBackend:
    """MODEL_MODE=dummy: shape-correct zero-motion chunks for routing checks."""

    def __init__(self, args):
        self.model_name = args.model_name + "-dummy"
        self.config = args.config
        self.checkpoint = None
        self.horizon = 50

    def infer(self, image_left, image_right, image_base, eef, grip, prompt, n_samples, no_state=False):
        chunk = np.zeros((n_samples, self.horizon, 16))
        chunk[..., 6] = chunk[..., 14] = 1.0
        chunk[..., 7], chunk[..., 15] = grip[1, 0], grip[1, 1]
        return chunk, None, 0.0


class Service:
    def __init__(self, args, backend):
        self.args = args
        self.backend = backend
        self.lock = threading.Lock()  # serialize GPU inference across kits
        self.sessions: dict[tuple[str, str], dict] = {}
        self.started = time.time()
        self.counts = {"observations": 0, "errors": 0}
        self.last_latency_ms = None

    def health(self):
        return {
            "ok": True,
            "model_mode": self.args.model_mode,
            "model_name": self.backend.model_name,
            "config": self.backend.config,
            "checkpoint": self.backend.checkpoint,
            "samples": self.args.n_samples,
            "action_len": self.backend.horizon,
            "sessions": [list(key) for key in self.sessions],
            "max_kits": self.args.max_kits,
            "uptime_s": round(time.time() - self.started, 1),
            "counts": self.counts,
            "last_latency_ms": self.last_latency_ms,
            "advantage": "not_served",
            "tracker_extrinsic": self.args.tracker_extrinsic,
            "output_wrist_frame": "training_G" if self.args.tracker_extrinsic else "input_anchor",
            "state_input": "dropped" if self.args.no_state else "used",
        }

    def start_session(self, body):
        key = (str(body["kit_id"]), str(body["session_id"]))
        kits = {kit for kit, _ in self.sessions} | {key[0]}
        if len(kits) > self.args.max_kits:
            raise RequestError(f"more than {self.args.max_kits} kits")
        self.sessions[key] = {"instruction": body.get("instruction"), "last_frame": -1, "last_ts": -1}
        return {"ok": True, "kit_id": key[0], "session_id": key[1]}

    def end_session(self, kit, session):
        return {"ok": True, "removed": self.sessions.pop((kit, session), None) is not None}

    def prompt_for(self, instruction):
        return self.args.prompt if self.args.prompt_mode == "fixed" or not instruction else instruction

    def observe(self, body):
        received = time.monotonic()
        key = (str(body["kit_id"]), str(body["session_id"]))
        session = self.sessions.get(key)
        if session is None:
            raise RequestError("unknown session; POST /sessions first")
        frame, stamp = int(body["frame_index"]), int(body["timestamp_ns"])
        if frame <= session["last_frame"] or stamp <= session["last_ts"]:
            raise RequestError("frame_index and timestamp_ns must increase within a session")
        stamps = body.get("image_timestamps_ns") or {}
        if stamps:
            skew = max(abs(int(v) - stamp) for v in stamps.values()) / 1e6
            if skew > self.args.max_skew_ms:
                raise RequestError(f"camera skew {skew:.1f} ms exceeds {self.args.max_skew_ms} ms")
        raw = "images_rgb8_b64" in body
        images = body.get("images_rgb8_b64") or body.get("images_b64") or {}
        for role in ("umi-left", "umi-right"):
            if role not in images:
                raise RequestError(f"missing image {role}")
        image_left = decode_image(images["umi-left"], raw)
        image_right = decode_image(images["umi-right"], raw)
        image_base = decode_image(images["pico"], raw) if "pico" in images else None
        rows = body.get("policy_state_raw")
        no_state = rows is None or self.args.no_state  # --no-state: pose only anchors the decode
        if rows is None:
            current_row = body.get("policy_state_row")
            if current_row is None:
                raise RequestError("pi05 needs current policy_state_row for action decoding")
            rows = [current_row, current_row]  # Structural input only; StateDropout removes conditioning.
        eef, grip = state_window(rows)
        instruction = body.get("instruction") or session["instruction"]
        prompt = self.prompt_for(instruction)
        n = self.args.n_samples
        with self.lock:
            queued_ms = (time.monotonic() - received) * 1000
            chunks, _, model_ms = self.backend.infer(
                image_left, image_right, image_base, eef, grip, prompt, n, no_state=no_state
            )
        session["last_frame"], session["last_ts"] = frame, stamp
        total_ms = (time.monotonic() - received) * 1000
        self.last_latency_ms = round(total_ms, 1)
        self.counts["observations"] += 1
        return {
            "kit_id": key[0],
            "session_id": key[1],
            "frame_index": frame,
            "timestamp_ns": stamp,
            "image_timestamps_ns": stamps,
            "policy": {
                "chunks": chunks.tolist(),
                "samples": n,
                "action_len": int(chunks.shape[1]),
                "action_dim": 16,
                "model_action_dim": 20,
                "action_freq": 30,
                "first_action_step_offset": 1,
                "layout": LAYOUT,
                "model_name": self.backend.model_name,
                "checkpoint": self.backend.checkpoint,
                "config": self.backend.config,
                "instruction": prompt,
                "delta_coordinate_frame": "body",
                "gripper_unit": "real_distance_0_118",
                "output_wrist_frame": "training_G" if self.args.tracker_extrinsic else "input_anchor",
                "state_input": "dropped" if self.args.no_state or no_state else "used",
                "rtc_prefix": "none",
            },
            "advantage": {
                "ready": False,
                "progress_delta": None,
                "score": None,
                "threshold": None,
                "is_ood": None,
                "ood_ready": False,
                "ood_reason": "advantage model not served",
                "history_source": None,
                "history_delta_ms": None,
                "episode_verified": None,
                "history_frame_index": None,
                "history_timestamp_ns": None,
                "history_error": None,
            },
            "latency_ms": {"queued": round(queued_ms, 1), "model": round(model_ms, 1), "total": round(total_ms, 1)},
        }


def make_handler(service: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if service.args.access_log:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _send(self, code, payload):
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(length) or b"{}")

        def _run(self, fn):
            try:
                self._send(200, fn())
            except (RequestError, KeyError, TypeError) as exc:
                service.counts["errors"] += 1
                self._send(422, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:  # keep serving; report the failure to the caller
                service.counts["errors"] += 1
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def do_GET(self):
            if self.path == "/health":
                return self._run(service.health)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path == "/sessions":
                return self._run(lambda: service.start_session(self._body()))
            if self.path == "/observations":
                return self._run(lambda: service.observe(self._body()))
            if self.path in ("/ood/policy", "/admin/reload", "/images"):
                self._body()
                return self._send(501, {"error": f"{self.path} is not implemented by the pi05 service"})
            self._send(404, {"error": "not found"})

        def do_DELETE(self):
            match = re.fullmatch(r"/sessions/([^/]+)/([^/]+)", self.path)
            if match:
                return self._run(lambda: service.end_session(*match.groups()))
            self._send(404, {"error": "not found"})

    return Handler


def parse_args():
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default=env("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(env("PORT", "18790")))
    p.add_argument("--model-mode", choices=("real", "dummy"), default=env("MODEL_MODE", "real"))
    p.add_argument("--checkpoint-dir", default=env("CKPT"))
    p.add_argument("--config", default=env("CONFIG", "pi05_umi_dual_mt18post_rtc_d24"))
    p.add_argument("--openpi-root", default=env("OPENPI_ROOT"))
    p.add_argument("--umi-inference-dir", default=env("UMI_INFER"))
    p.add_argument("--norm-stats", default=env("NORM_STATS") or None)
    p.add_argument("--device", default=env("DEVICE", "cuda:0"))
    p.add_argument("--num-denoise-steps", type=int, default=int(env("NUM_DENOISE_STEPS", "10")))
    p.add_argument("--n-samples", type=int, default=int(env("N_SAMPLES", "10")))
    p.add_argument("--prompt", default=env("PROMPT", "Fold the cloths."))
    p.add_argument(
        "--prompt-mode",
        choices=("fixed", "instruction"),
        default=env("PROMPT_MODE", "fixed"),
        help="fixed: always --prompt (training prompt); instruction: use the session instruction",
    )
    p.add_argument("--model-name", default=env("MODEL_NAME", "pi05_mt18post_rtc_d24_ep4"))
    p.add_argument("--max-kits", type=int, default=int(env("MAX_KITS", "2")))
    p.add_argument("--max-skew-ms", type=float, default=float(env("MAX_SKEW_MS", "25")))
    p.add_argument("--warmup", type=int, default=int(env("WARMUP", "2")))
    p.add_argument("--access-log", action="store_true")
    p.add_argument(
        "--no-state",
        action="store_true",
        default=env("NO_STATE", "") == "1",
        help="drop state conditioning (StateDropout prob=1); poses still anchor the output",
    )
    p.add_argument(
        "--tracker-extrinsic",
        default=env("TRACKER_EXTRINSIC") or None,
        help="JSON with per-hand C (T_tracker = T_G @ C); unset = pass-through",
    )
    return p.parse_args()


def main():
    args = parse_args()
    backend = DummyBackend(args) if args.model_mode == "dummy" else Pi05Backend(args)
    if args.warmup and args.model_mode == "real":
        rng = np.random.default_rng(0)
        cur = np.array([0.3, 0.2, 0.1, 0, 0, 0, 1], np.float32)
        eef = np.stack([np.stack([cur, cur]), np.stack([cur, cur])])
        grip = np.full((2, 2), 80.0, np.float32)
        for i in range(args.warmup):
            img = rng.integers(0, 255, (IMAGE_SIDE, IMAGE_SIDE, 3), dtype=np.uint8)
            _, _, ms = backend.infer(img, img, img, eef, grip, args.prompt, args.n_samples)
            print(f"[warmup] {i} N={args.n_samples} model={ms:.0f} ms", flush=True)
    service = Service(args, backend)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(
        f"[ready] pi05 dagger service {args.model_mode} {backend.model_name} on "
        f"http://{args.host}:{args.port} N={args.n_samples}",
        flush=True,
    )
    httpd.serve_forever()


if __name__ == "__main__":
    main()
