# Model adapters (optional)

The CPU demo does not require a model backend. The local process scheduler requires Linux with `/proc` and an administrator-approved worker. `DAGGER_MODEL_ROOT` constrains checkpoint paths; it does not sandbox the worker. Do not run untrusted code or load untrusted weights.

## Generic executable worker

Provide an absolute `DAGGER_MODEL_ROOT` and a `DAGGER_MODEL_COMMAND` JSON argv array, for example:

```dotenv
DAGGER_MODEL_ROOT=/absolute/path/to/approved-checkpoints
DAGGER_MODEL_COMMAND='["/path/to/python","/path/to/worker.py","--checkpoint","{model_path}"]'
```

No shell is invoked by the generic scheduler. Template names are `kit_id`, `model_version`, `run_id`, and `model_path`; literal braces must be doubled. A legacy request without a path can use `model_root/model_version`. Checkpoints must resolve beneath the configured root, including after symlink resolution. Optional `oss://bucket/key` identifiers require `DAGGER_OSS_MOUNT_ROOT`; they only resolve existing mounts, never download anything.

The worker receives `DAGGER_MODEL_KIT_ID`, `DAGGER_MODEL_VERSION`, `DAGGER_MODEL_RUN_ID`, and `DAGGER_MODEL_PATH`. After loading the model, connect to `ws://{DAGGER_WS_HOST}{DAGGER_WS_PATH}` with `DAGGER_WS_TOKEN` in the `X-Dagger-Token` header and register as `model/model` with the injected identity. For the separate aligned subscription use `DAGGER_ALIGNED_WS_URL`, injected by the room service with its actual bound port. Register the prediction socket and use the same identity and token as specified in the [protocol](protocol.md). Keep the relay model connection open, and do not daemonize or detach helpers from the worker's process group.

Use a fresh private `DAGGER_SCHEDULER_STATE_DIR` when changing deployments. Do not share it with another running server. Keep listener addresses stable across restarts if workers are expected to reconnect. A room that stays empty for `DAGGER_ROOM_IDLE_KILL_SEC` is reclaimed along with its worker; stopping the server itself does not terminate workers. Checkpoint paths may appear in room state and model ACKs, so restrict the control plane to trusted peers.

The [CPU demo](../examples/cpu_demo.py) demonstrates the socket exchange with an in-process model client that emits a synthetic marker.
