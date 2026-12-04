# Bimanual UMI π0.5 Inference

The streaming adapter receives aligned UMI observations, samples candidate actions with π0.5, restores absolute trajectories, and sends predictions back to the client.

## Layout

```text
cloud/inference/
├── run_service.sh                         # Start the policy service
├── umi_aligned_stream_fusedslots.py        # Subscribe, restore trajectories, and send predictions
└── policy/
    ├── pi05_dagger_service.py              # HTTP policy service
    └── umi_inference/
        ├── umi_pi05_dual_server.py         # Load the model and run inference
        ├── umi_decode.py                  # Convert actions and poses
        └── umi_spline.py                  # Interpolate trajectories
```

## Dependencies

Use an OpenPI UMI configuration that matches the checkpoint and a Python/GPU environment with Torch, JAX, NumPy, SciPy, Pillow, and Transformers. The streaming adapter also needs `websockets` and an adapter for the synchronization server.

Provide `model.safetensors`, the matching `norm_stats.json`, and `model/paligemma-3b-pt-224/tokenizer.model` from the OpenPI checkout. Supply third-party code and model assets through the runtime environment.

## Start the Policy Service

From this directory, set paths, configuration, and prompt to match the model:

```bash
export VENV_PY=/path/to/model-env/bin/python
export OPENPI_ROOT=/path/to/matching-openpi
export CKPT=/path/to/checkpoint
export NORM_STATS="$CKPT/assets/<asset_id>/norm_stats.json"
export CONFIG=pi05_umi_dual_stack-umi_2000epi_v1_noig
export PROMPT="object-stacking"
export MODEL_NAME=pi05_umi PORT=18796
export PROMPT_MODE=fixed N_SAMPLES=10 NUM_DENOISE_STEPS=10
export STATE_DROPOUT_PROB=0 INCLUDE_INTER_GRIPPER=0 NO_STATE=0
export RTC_ACTION_CONDITIONING=0 RTC_PREFILL_STEPS=0
bash run_service.sh fg
```

Check the service with `curl -fsS http://127.0.0.1:18796/health`. Press `Ctrl+C` to stop it.

## Streaming Integration

```text
Aligned stream (8766) → streaming adapter → π0.5 HTTP → absolute trajectories and encoding → relay (80) → client
```

The deployment-specific `server.profile_worker` uses `model_runtime.env` to handle authenticated registration, room identity, and state adaptation. The scheduler supplies the model identity, paths, ports, and `DAGGER_WS_*` authentication variables before launching:

```bash
export INFER_ROOT=/path/to/steerumi/cloud/inference
export SERVER_ROOT=/path/to/sync-server
export SERVER_PYTHON=/path/to/server-env/bin/python
cd "$SERVER_ROOT"
PYTHONPATH="$SERVER_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
"$SERVER_PYTHON" -m server.profile_worker \
  --deployment-dir "$INFER_ROOT" \
  --runtime-env "$SERVER_ROOT/model_runtime.env" \
  --stream-script "$INFER_ROOT/umi_aligned_stream_fusedslots.py" \
  --work-dir "$SERVER_ROOT/model-state/profiles" \
  --start-timeout 600 \
  --aligned-url ws://127.0.0.1:8766
```

The worker starts and manages the model process and calls `stream.run(args)`. Running the stream CLI directly requires equivalent registration and state adaptation.

## Interfaces

- **HTTP** exposes `GET /health`, `POST /sessions`, `POST /observations`, and `DELETE /sessions/{kit}/{session}`.
- **Inputs** include two 224×224 wrist RGB images and two consecutive 23-dimensional state vectors containing wrist positions, `xyzw` quaternions, and gripper distances.
- **Output** is `policy.chunks` with shape `[10, 50, 16]). Each hand contributes position, an `xyzw` quaternion, and absolute gripper distance. All steps use the input frame's body pose as their common anchor for restoring deltas.
- **Wire format** uses absolute trajectories, `fixed4_zlib`, schema 4, little-endian int32, scale 10000, a 30 Hz action rate, and a first-step offset of 1.

Decoding still requires the current pose when state conditioning is disabled or the adjacent state is missing. Coordinate frames, extrinsics, and gripper units must match collection and training. The compatibility placeholder `advantage` reports `ready=false`.
