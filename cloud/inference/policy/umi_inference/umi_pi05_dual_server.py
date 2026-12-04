#!/usr/bin/env python3
# ruff: noqa: E402
"""Load a dual-hand UMI pi05 policy and decode world-frame EEF targets.

Observations contain left/right RGB images, eef_pose [2, 2, 7], gripper
[2, 2], and an optional prompt. Axes are [previous/current, left/right];
poses use xyz+xyzw. Each relative action is composed with its current
hand pose. Results contain raw and optionally resampled trajectories
under the L and R keys."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

import umi_decode
import umi_spline

DEFAULT_CONFIG = "pi05_umi_dual_fixedslice"
DEFAULT_PROMPT = "task601"
DEFAULT_UPSAMPLE = 4

_TEMP_MODEL_CWDS: list[tempfile.TemporaryDirectory] = []

def add_openpi_to_path(openpi_root: Path) -> None:
    """Add the selected OpenPI source tree to the import path."""
    src = (Path(openpi_root) / "src").resolve()
    if not (src / "openpi").is_dir():
        raise FileNotFoundError(f"openpi package not found under {src}")
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))


def prepare_model_assets(model_dir: Path | None) -> None:
    """Make OpenPI's fixed relative tokenizer path reachable (resolve real paths first)."""
    if model_dir is None:
        return
    if Path("model/paligemma-3b-pt-224/tokenizer.model").exists():
        return
    source = Path(model_dir) / "paligemma-3b-pt-224" / "tokenizer.model"
    if not source.exists():
        print(f"[warn] tokenizer not found at {source}; continuing with current cwd", flush=True)
        return
    temp_cwd = tempfile.TemporaryDirectory(prefix="umi_dual_server_")
    _TEMP_MODEL_CWDS.append(temp_cwd)
    root = Path(temp_cwd.name)
    (root / "model").symlink_to(Path(model_dir).resolve(), target_is_directory=True)
    os.chdir(root)
    print(f"[info] tokenizer cwd: {root / 'model'} -> {model_dir}", flush=True)


def resolve_eef_extrinsic(spec) -> np.ndarray | None:
    """Build the optional (4,4) gripper-frame extrinsic E. Accepts None (identity),
    a (4,4) array/nested list, a .npy path, or a float z = pure translation [0,0,z]."""
    if spec is None:
        return None
    if isinstance(spec, (int, float)):
        e = np.eye(4, dtype=np.float32)
        e[2, 3] = float(spec)
        return e
    if isinstance(spec, (str, Path)):
        e = np.load(Path(spec))
    else:
        e = np.asarray(spec, dtype=np.float32)
    return np.asarray(e, dtype=np.float32).reshape(4, 4)


def resolve_norm_stats(checkpoint_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    cand = sorted((Path(checkpoint_dir) / "assets").glob("*/norm_stats.json"))
    if not cand:
        raise FileNotFoundError(f"No norm_stats.json under {checkpoint_dir}/assets; pass norm_stats=")
    return cand[0].resolve()


def _reshape_window(arr, per_hand_dim: int):
    """Coerce a [prev,cur] x [L,R] window to (2, 2, per_hand_dim). Accepts (2,2,d),
    (2, 2*d), or a flat (2*2*d) buffer."""
    a = np.asarray(arr, dtype=np.float32)
    return a.reshape(2, 2, per_hand_dim)

class UmiPi05DualServer:
    """Loads the trained dual-hand policy once and turns observations into per-hand
    world EEF targets."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        config: str = DEFAULT_CONFIG,
        openpi_root: str | Path | None = None,
        norm_stats: str | Path | None = None,
        device: str = "cuda:0",
        num_denoise_steps: int = 10,
        prompt: str = DEFAULT_PROMPT,
        model_dir: str | Path | None = None,
        rotation_repr: str | None = None,
        enable_torch_compile: bool = False,
        upsample: int = DEFAULT_UPSAMPLE,
    ):
        if openpi_root is not None:
            add_openpi_to_path(openpi_root)

        checkpoint_dir = Path(checkpoint_dir).resolve()
        norm_stats_path = resolve_norm_stats(checkpoint_dir, norm_stats)
        if model_dir is None and openpi_root is not None:
            model_dir = Path(openpi_root) / "model"
        prepare_model_assets(model_dir if (model_dir and Path(model_dir).exists()) else None)

        from openpi.policies import policy_config as _policy_config
        from openpi.training import config as _config

        train_config = _config.get_config(config)
        # Resolve normalization assets relative to the selected checkpoint.
        import os as _os_assets
        if _os_assets.environ.get("CKPT_ASSETS", "0") == "1":
            import dataclasses as _asset_dc
            train_config = _asset_dc.replace(
                train_config,
                data=_asset_dc.replace(
                    train_config.data,
                    assets=_asset_dc.replace(train_config.data.assets, assets_dir=str(checkpoint_dir / "assets")),
                ),
            )
            print(f"[info] CKPT_ASSETS=1 -> assets_dir={checkpoint_dir / 'assets'}", flush=True)
        # Apply model-specific inference settings from the environment.
        import os as _os_ov, dataclasses as _dc_ov
        _ov = {}
        _v = _os_ov.environ.get("STATE_DROPOUT_PROB")
        if _v not in (None, ""): _ov["state_dropout_prob"] = float(_v)
        _v = _os_ov.environ.get("INCLUDE_INTER_GRIPPER")
        if _v not in (None, ""): _ov["include_inter_gripper_state"] = _v.strip().lower() not in ("0", "false", "no", "off")
        _mv = {}
        _v = _os_ov.environ.get("RTC_ACTION_CONDITIONING")
        if _v not in (None, ""): _mv["rtc_action_conditioning"] = _v.strip().lower() not in ("0", "false", "no", "off")
        # Apply only fields supported by the selected configuration.
        _skip = {k: v for k, v in _ov.items() if not hasattr(train_config.data, k)}
        _ov = {k: v for k, v in _ov.items() if hasattr(train_config.data, k)}
        _skip.update({k: v for k, v in _mv.items() if not hasattr(train_config.model, k)})
        _mv = {k: v for k, v in _mv.items() if hasattr(train_config.model, k)}
        if _ov:
            train_config = _dc_ov.replace(train_config, data=_dc_ov.replace(train_config.data, **_ov))
        if _mv:
            train_config = _dc_ov.replace(train_config, model=_dc_ov.replace(train_config.model, **_mv))
        if _ov or _mv:
            print(f"[info] override via env: data={_ov} model={_mv}", flush=True)
        if _skip:
            print(f"[info] env override SKIPPED (field absent in this config lineage): {_skip}", flush=True)
        data = train_config.data  # LeRobotUmiDataConfig

        # Reject normalization statistics that exceed the model dimensions.
        import json as _json
        _adim = int(train_config.model.action_dim)
        def _stat_dim(_v):
            for _k in ("q01", "mean", "std", "q99"):
                if isinstance(_v.get(_k), list):
                    return len(_v[_k])
            return None
        _nsj = _json.loads(Path(norm_stats_path).read_text())
        _nsj = _nsj.get("norm_stats", _nsj)
        _bad = {_k: _stat_dim(_v) for _k, _v in _nsj.items()
                if isinstance(_v, dict) and _stat_dim(_v) and _stat_dim(_v) > _adim}
        if _bad:
            raise ValueError(
                f"Normalization dimensions {_bad} exceed model action_dim={_adim} "
                f"(config={config!r}, norm_stats={norm_stats_path}). "
                "Use normalization statistics from the matching checkpoint.")

        self.rotation_repr = rotation_repr or getattr(data, "rotation_repr", "rot6d")
        self.num_hands = getattr(data, "num_hands", 2)
        if self.num_hands != 2:
            raise ValueError(f"This server is for DUAL-hand UMI configs (num_hands=2); "
                             f"config {config!r} has num_hands={self.num_hands}. "
                             f"Use umi_pi05_server for single-hand.")
        self.left_image_key = data.left_wrist_image_key or "observation.images.left"
        self.right_image_key = data.right_wrist_image_key or "observation.images.right"
        # A base camera is optional and determined by the model configuration.
        self.base_image_key = getattr(data, "base_image_key", None)
        self._base_missing_warned = False
        self.horizon = train_config.model.action_horizon
        self.prompt = prompt
        self.upsample = max(int(upsample), 1)
        self._rd = umi_decode.rot_dim(self.rotation_repr)   # 6 for rot6d
        self._per_hand_action = 3 + self._rd + 1            # 10 for rot6d
        self._hand_cols = {
            "L": (0, self._per_hand_action),
            "R": (self._per_hand_action, 2 * self._per_hand_action),
        }

        print(f"[info] DUAL config={config} rotation_repr={self.rotation_repr} "
              f"L_img={self.left_image_key} R_img={self.right_image_key} horizon={self.horizon}", flush=True)
        print(f"[info] checkpoint={checkpoint_dir}\n[info] norm_stats={norm_stats_path}", flush=True)
        if self.upsample > 1:
            n_out = umi_spline.num_samples_for(self.horizon, self.upsample)
            print(f"[info] spline upsample x{self.upsample}: {self.horizon} -> {n_out} samples/chunk/hand", flush=True)

        if not enable_torch_compile:
            import torch
            torch.compile = lambda fn, *a, **k: fn  # type: ignore[assignment]

        self.policy = _policy_config.create_trained_policy(
            train_config,
            checkpoint_dir,
            default_prompt=prompt,
            norm_stats_path=norm_stats_path,
            pytorch_device=device,
            sample_kwargs={"num_steps": num_denoise_steps},
        )

        # Normalize RTC prefixes in the same action space used by the policy.
        import os as _os
        from openpi import transforms as _T
        from openpi.shared import normalize as _norm_mod
        _dc = train_config.data.create(train_config.assets_dirs, train_config.model)
        _ns = _norm_mod.deserialize_json(open(norm_stats_path).read())
        self._act_norm = _T.Normalize(_ns, use_quantiles=_dc.use_quantile_norm)
        self._action_dim = int(train_config.model.action_dim)
        self._rtc_prefill = int(_os.environ.get("RTC_PREFILL_STEPS", "2"))
        # Clamp the prefix length to the model's trained RTC delay range.
        self._rtc_max_delay = int(getattr(train_config.model, "rtc_max_delay", 15) or 15)
        # Fall back to no prefix when mean position change is below this threshold.
        self._rtc_static_m = float(_os.environ.get("RTC_STATIC_PREFIX_M", "0.0005"))
        self._last = None
        print(f"[info] RTC prefill: steps={self._rtc_prefill} action_dim={self._action_dim} "
              f"quantile={_dc.use_quantile_norm}", flush=True)

    def _decode_upsample_hand(self, current_pose7, rel_10, upsample):
        """One hand: rel chunk (H,10) + current pose (7,) -> per-hand result dict
        (identical field layout to the single-hand server)."""
        pos, quat, gripper = umi_decode.decode_actions_to_world(
            current_pose7, rel_10, self.rotation_repr, eef_extrinsic=None
        )
        raw_pose = np.concatenate([pos, quat], axis=-1).astype(np.float32)  # (H,7)
        raw_grip = gripper.astype(np.float32)                               # (H,)
        pos_i, quat_i, grip_i, times = umi_spline.resample_pose_chunk(pos, quat, gripper, upsample=upsample)
        target_eef_pose = np.concatenate([pos_i, quat_i], axis=-1).astype(np.float32)  # (M,7)
        return {
            "target_eef_pose": target_eef_pose,
            "target_gripper": grip_i.astype(np.float32),
            "times": times.astype(np.float32),
            "num_samples": int(target_eef_pose.shape[0]),
            "upsample": int(upsample),
            "target_eef_pose_raw": raw_pose,
            "target_gripper_raw": raw_grip,
            "rel_actions": np.asarray(rel_10, dtype=np.float32),
        }

    def infer(self, observation: dict) -> dict:
        eef = _reshape_window(observation["eef_pose"], 7)   # (2,2,7) [time][hand]
        grip = _reshape_window(observation["gripper"], 1)[..., 0]  # (2,2) [time][hand]
        prompt = observation.get("prompt", self.prompt)
        image_left = np.asarray(observation["image_left"])
        image_right = np.asarray(observation["image_right"])

        obs = {
            "observation.state.eef_pose": eef,          # (2,2,7) time x hand x 7
            "observation.state.gripper_width": grip,    # (2,2)   time x hand
            self.left_image_key: image_left,
            self.right_image_key: image_right,
            "prompt": prompt,
        }
        # Report missing base images for configurations trained with this camera.
        if self.base_image_key is not None:
            image_base = observation.get("image_base")
            if image_base is not None:
                obs[self.base_image_key] = np.asarray(image_base)
            elif not self._base_missing_warned:
                self._base_missing_warned = True
                print(f"[warn] config declares base_image_key={self.base_image_key} but the "
                      f"observation carries no 'image_base' -> base_0_rgb will be zero-filled "
                      f"with mask=False (the model trained WITH this view)", flush=True)
        # Re-express committed RTC actions in the current observation frame.
        prefill_kwargs = {}
        committed = observation.get("committed_steps")
        rtc_info = None
        if self._rtc_prefill > 0 and committed is not None and self._last is not None:
            c = int(committed); d = int(self._rtc_prefill)
            hint = observation.get("rtc_freeze_len")
            if hint is not None:
                try:
                    d = max(1, min(int(hint), self._rtc_max_delay))
                except (TypeError, ValueError):
                    pass
            la = self._last
            d = min(d, la["absL"].shape[0] - c) if c >= 0 else d
            moves = None
            if c >= 0 and d >= 2:
                seg = np.concatenate([la["absL"][c:c + d, :3], la["absR"][c:c + d, :3]], axis=1)
                moves = float(np.linalg.norm(np.diff(seg, axis=0), axis=1).mean())
            rtc_info = {"committed": c, "hint": hint, "prefix_len": d, "prefix_motion_m": moves}
            if moves is not None and moves < self._rtc_static_m:
                rtc_info["fallback"] = "static_prefix"
                d = 0
            if d > 0 and c >= 0 and la["absL"].shape[0] >= c + d:
                relL = umi_decode.encode_actions_from_world(
                    eef[1, 0], la["absL"][c:c + d], la["gripL"][c:c + d], self.rotation_repr)
                relR = umi_decode.encode_actions_from_world(
                    eef[1, 1], la["absR"][c:c + d], la["gripR"][c:c + d], self.rotation_repr)
                raw20 = np.concatenate([relL, relR], axis=1)                       # (d,20)
                normed = np.asarray(self._act_norm({"actions": raw20})["actions"], np.float32)
                full = np.zeros((self.horizon, self._action_dim), np.float32)      # (H,32)
                full[:d, :normed.shape[1]] = normed
                prefill_kwargs = {"prefill_actions": full, "prefill_len": d}
        # Forward RTC prefill through the policy sampler's keyword arguments.
        if prefill_kwargs:
            saved_kwargs = self.policy._sample_kwargs
            self.policy._sample_kwargs = {**saved_kwargs, **prefill_kwargs}
            try:
                result = self.policy.infer(obs)
            finally:
                self.policy._sample_kwargs = saved_kwargs
            if not getattr(self, "_rtc_logged", False):
                self._rtc_logged = True
                print(f"[info] RTC prefill active: committed={committed} prefix_len={prefill_kwargs['prefill_len']}", flush=True)
            self._rtc_count = getattr(self, "_rtc_count", 0) + 1
            if self._rtc_count % 20 == 1:
                print(f"[rtc] #{self._rtc_count} {rtc_info}", flush=True)
        elif rtc_info is not None and rtc_info.get("fallback"):
            print(f"[rtc] fallback no-prefix: {rtc_info}", flush=True)
        else:
            result = self.policy.infer(obs)
        actions = np.asarray(result["actions"], dtype=np.float32)  # (H, 20)

        try:
            upsample = max(int(observation.get("upsample", self.upsample)), 1)
        except (TypeError, ValueError):
            upsample = self.upsample

        out: dict = {"horizon": int(actions.shape[0]), "rotation_repr": self.rotation_repr, "num_hands": 2}
        for hi, hand in enumerate(("L", "R")):
            c0, c1 = self._hand_cols[hand]
            cur_pose = eef[1, hi]                 # current absolute pose for this hand (7,)
            out[hand] = self._decode_upsample_hand(cur_pose, actions[:, c0:c1], upsample)
        # remember absolute targets (base frame) + grippers for the next RTC prefill build
        self._last = {
            "seq": observation.get("seq"),
            "absL": np.asarray(out["L"]["target_eef_pose_raw"], np.float32),
            "absR": np.asarray(out["R"]["target_eef_pose_raw"], np.float32),
            "gripL": np.asarray(out["L"]["target_gripper_raw"], np.float32),
            "gripR": np.asarray(out["R"]["target_gripper_raw"], np.float32),
        }
        return out

_SERVER: UmiPi05DualServer | None = None


def init_server(**kwargs) -> UmiPi05DualServer:
    global _SERVER
    _SERVER = UmiPi05DualServer(**kwargs)
    return _SERVER


def infer_target_eef(observation: dict) -> dict:
    if _SERVER is None:
        raise RuntimeError("call init_server(...) once before infer_target_eef(...)")
    return _SERVER.infer(observation)

def run_selftest(server: UmiPi05DualServer) -> None:
    print("[selftest] one dual inference on synthetic obs...", flush=True)
    cur = np.array([0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    prev = cur.copy(); prev[0] -= 0.01
    eef = np.stack([np.stack([prev, cur]), np.stack([prev, cur])], axis=1)  # (2,2,7)
    obs = {
        "image_left": np.zeros((480, 640, 3), dtype=np.uint8),
        "image_right": np.zeros((480, 640, 3), dtype=np.uint8),
        "eef_pose": eef,
        "gripper": np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32),
        "prompt": server.prompt,
    }
    t0 = time.time()
    out = infer_target_eef(obs)
    dt = (time.time() - t0) * 1000
    print(f"[selftest] OK infer={dt:.0f}ms horizon={out['horizon']} hands={out['num_hands']}", flush=True)
    for hand in ("L", "R"):
        h = out[hand]
        print(f"[selftest] {hand}: raw{h['target_eef_pose_raw'].shape} -> interp{h['target_eef_pose'].shape} "
              f"first_pose={np.round(h['target_eef_pose'][0], 4)} grip0={h['target_gripper'][0]:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="UMI pi05 DUAL-hand inference core (self-test / wiring)")
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--openpi-root", type=Path, default=None)
    ap.add_argument("--norm-stats", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-denoise-steps", type=int, default=10)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--upsample", type=int, default=DEFAULT_UPSAMPLE)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    server = init_server(
        checkpoint_dir=args.checkpoint_dir, config=args.config, openpi_root=args.openpi_root,
        norm_stats=args.norm_stats, device=args.device, num_denoise_steps=args.num_denoise_steps,
        prompt=args.prompt, model_dir=args.model_dir, upsample=args.upsample,
    )
    if args.selftest:
        run_selftest(server)
    else:
        print("[ready] dual model loaded.", flush=True)


if __name__ == "__main__":
    main()
