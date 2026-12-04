# UMI Online DAgger Architecture and Setup

Module boundaries and interfaces for the four parts of the pipeline.

UMI Online DAgger connects distributed collection, cloud data processing, model training, and the next collection round. A deployment needs a stateful Metadata API, a standalone loop controller, processing workers, and a collection platform with devices. Object storage holds videos, datasets, and models. The database tracks their identities, versions, URIs, and processing results.

The four sections explain each module's role, connections, and outputs. The interfaces follow the UMI native path in `prime-data`. Upload, inference, OOD detection, and training execution are external modules. Example IDs, buckets, and resources are illustrative. Running the original repository requires its configuration publishing system and algorithm assets.

Round r1 deploys the SFT checkpoint selected when the run is created. Each round deploys the model, collects and processes data, freezes and packages the dataset, trains, then advances. After training saves the new model, the controller records the transition. The next round deploys that model.

## 1 Shared Metadata API and Database

### 1.1 Responsibilities and Connections

The Metadata API serves collection intake, data processing, and orchestration. It registers episodes, creates and dispatches jobs, records processing and quality results, tracks datasets and model and collection deployment state, and reports whether the round can advance. The controller and workers access the database through the HTTP API.

```mermaid
%% figure:metadata
flowchart TB
    A["Collection intake<br/>Register episodes and their sources"]
    B["Processing workers<br/>Claim jobs and report results"]
    C["Loop controller<br/>Read state and coordinate work"]
    A --> M
    B --> M
    C --> M
    M["Metadata API<br/>Query, validate, and advance jobs"] <--> P[("PostgreSQL<br/>State, versions, and lineage")]
```

Figure 1. The modules access PostgreSQL through the Metadata API. When a job finishes, the API checks dependencies and quality gates and creates downstream jobs. Periodic reconciliation picks up missed transitions.

### 1.2 Database Structure

A DAgger run links uploaded episodes and processing results, per-round training datasets, and orchestration jobs. One run can span multiple UMI devices, recordings, and training rounds. The run ID links them.

Use PostgreSQL for relationships, state, and versions. Keep raw video, processed artifacts, packaged datasets, and models in object storage and record their URIs in the database.

```mermaid
%% figure:database
flowchart LR
    subgraph R["DAgger run"]
        direction LR
        subgraph A["Episode intake and processing"]
            direction TB
            E["Episode registration<br/>Run, device, and source model"]
            ES["Episode jobs<br/>Conversion, labeling, QC, and review"]
            O["Qualified data and artifacts<br/>Conversion and label versions"]
            E --> ES --> O
        end
        subgraph B["Per-round dataset packaging"]
            direction TB
            D["Round dataset<br/>Run, round, and SOP"]
            DM["Fixed members and versions<br/>Episodes, conversions, and labels"]
            P["Frozen package<br/>Manifest and checksums"]
            D --> DM --> P
        end
        subgraph C["Online DAgger orchestration jobs"]
            direction TB
            S["Deployment, packaging, and training jobs<br/>Status and artifacts"]
            T["Deployment and training details<br/>Model identity, acknowledgments, and results"]
            I["Job dependencies<br/>Package feeds current training<br/>Model feeds next deployment"]
            S --> T --> I
        end
        A -. "Qualified episodes and versions" .-> B
        B -. "Frozen package" .-> C
    end
    style R fill:#e0f3ee,stroke:#198b7a
    style A fill:#ffffff,stroke:#c8d5e2
    style B fill:#ffffff,stroke:#c8d5e2
    style C fill:#ffffff,stroke:#c8d5e2
    style E fill:#e0f3ee,stroke:#198b7a
    style D fill:#e0f3ee,stroke:#198b7a
    style S fill:#e0f3ee,stroke:#198b7a
    style O fill:#eaf0ff,stroke:#4778da
    style P fill:#eaf0ff,stroke:#4778da
    style I fill:#eaf0ff,stroke:#4778da
```

Figure 1a. The outer box is one run. Solid lines link records within each group. Dotted lines show how qualified recordings and versions enter a dataset and how orchestration jobs reference frozen packages. Figure 2 shows execution order. Appendix A lists tables, fields, types, and constraints.

**Episode intake and processing.** Registration links each episode to its run and records the actual device, collection specification, source model, and raw URI. The episode's own ID links its conversion, labeling, QC, and review jobs. These links support both run-level queries and episode-level tracing.

Reprocessing or relabeling creates a new version and preserves earlier jobs. Conversion records describe artifacts such as frame counts, formats, and time ranges. Label records track how valid segments were produced and versioned. Independent QC and review jobs determine whether data qualifies.

**Per-round dataset packaging.** Once collection and quality gates pass, the controller selects qualified recordings for each SOP in the round. The manifest fixes episode membership, conversion builds, and valid-segment label versions. The packaging worker uses this manifest. Later conversions and labels do not change a frozen dataset. Retain the manifest, version references, snapshot, and checksums to reproduce the same training input.

**Online DAgger orchestration jobs.** Deployment, packaging, and training use the same claim, status, retry, and output mechanisms as processing jobs. Orchestration jobs belong to a run, while processing jobs belong to an episode. Packaging references the frozen dataset, training references completed packages, and deployment references the previous round's model. Deployment and training details record model identity, platform acknowledgments, training parameters, and results. The controller uses these records to decide when to wait, package, train, or deploy.

Example for run 42, with the selected base model deployed in r1:

1. A device uploads and registers episode 10001 under run 42. Conversion job 2001 produces build v1.
2. Dataset 501 selects episode 10001 and pins the build from job 2001 and the chosen label. A later v2 leaves dataset 501 intact.
3. Job 4001 packages dataset 501. Training job 5001 uses that package and saves a new model.
4. Deployment job 6001 uses that model in r2. These links trace the deployed model back to the package, episodes, and processing versions.

Prevent duplicate episode registrations, multiple current versions of a job, and conflicting datasets when retrying a round. See Appendix A.13 for uniqueness and freeze idempotency.

### 1.3 Shared HTTP Protocol

The Metadata API uses HTTP and JSON. Write requests use `Content-Type: application/json`. Paths are relative to `METADATA_BASE_URL`. Deploy on a controlled network and manage access through your own gateway. Supply your own platform account.

| Purpose | Endpoint | Key details |
| --- | --- | --- |
| Create and manage a run | `POST /runs`, `GET /runs/{run_id}`, `PATCH /runs/{run_id}` | Supply `name`, `base_checkpoint_uri`, `rollout_quota`, `deliver_count`, and `config`. Patch `status` to pause or resume. |
| Register raw data | `POST /api/episodes/register` | Supply collection identity, run and source model, SOP, and raw URI. See Section 3. |
| Create an orchestration job | `POST /steps` | Send `{run_id, kind}` to create `train` or `deploy`. Delivery preparation creates `deliver` jobs. |
| Claim a job | `POST /steps/claim` | Query by `kind` and `worker_id`. Automated workers also supply `worker_revision`. Returns 200 with a job or 204 when none is available. |
| Renew or release a lease | `POST /steps/renew-lease`, `POST /steps/release` | Query by `step_id`, `worker_id`, and `attempt`. Returns 409 for an ownership, attempt, or lease mismatch. |
| Report episode processing | `PATCH /steps/{step_id}` | Send `status`, `worker_id`, `attempt`, outputs, and QC evidence. Review jobs also send `result`. |
| Report training | `POST /steps/{step_id}/complete` or `/fail` | Completion records the model, input lineage, and artifacts. Delivery and deployment have dedicated completion protocols. |

Use the `attempt` from the claim response. Reject late results from earlier attempts.

```http
POST /steps/claim?kind=convert&worker_id=umi-convert-01
     &worker_revision=example-revision
→ 200 with job, episode context, attempt, and frozen job snapshot
  or 204 if the queue is empty

POST /steps/renew-lease?step_id=2001
     &worker_id=umi-convert-01&attempt=1

PATCH /steps/2001
Content-Type: application/json
```

```json
{
  "status": "done", "worker_id": "umi-convert-01", "attempt": 1,
  "output_uri": "oss://example-build/episode_001/v1/",
  "output_region": "cn-beijing", "frame_count": 900,
  "codebase_version": "v3.0",
  "image_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "pipeline_record_uri": "oss://example-build/episode_001/v1/pipeline/convert_v1.json"
}
```

A conversion job also submits the evidence required by its contract, such as the QC report and timeline. The API validates ownership, saves results, and advances downstream jobs in one transaction. Episode processing state derives from `steps`. Callers cannot set `deliver_ready` directly.

### 1.4 Setup

Implement the API, database migrations, dependency planner, lease claiming and recovery, and periodic reconciliation. Claim jobs with row locks, verify `worker_id` and `attempt` on reports, and use transactions and unique constraints for freezing. The original repository uses DomainPackage, Revision, and meta-store to freeze methods, recipes, and job snapshots. A simpler deployment can retain versioned workflows and execution parameters by pinning each running job's configuration.

## 2 Standalone Online DAgger Loop Controller

### 2.1 Responsibilities and Main Loop

The controller polls the Metadata API for the current round, deployment and collection state, data readiness, packaging, and training results. Each tick takes one orchestration action. The controller publishes models and collection tasks, freezes data and creates packaging jobs, creates training jobs, or records round advancement. Workers package data and train. The Metadata API advances individual episode jobs.

![Figure 2. Five-stage online DAgger loop](assets/controller.svg)

Figure 2. The five stages run clockwise from deployment through collection and processing, dataset freezing and packaging, training, and round advancement. Run creation precedes the loop. Round r1 deploys the selected base model. Training samples this round's DAgger data and historical data at 1:1. Historical data includes static SFT data and DAgger data from completed rounds.

Collection and processing overlap. Once collection closes and enough cloud data qualifies, the controller freezes and packages the data. After the package is ready, training starts. When training succeeds, the controller records advancement, updates the round and model references, and starts the next deployment.

### 2.2 Create an Online DAgger Run

Create a run before starting the controller. A versioned SOP defines a collection task and keeps its definition consistent across rounds.

| Input | Required information |
| --- | --- |
| Run and model | Run name, creator, selected SFT checkpoint URI, model contract, `norm_stats` reference, and model output directory. |
| Tasks and quotas | SOP code and version, static SFT dataset URI, per-round `rollout_quota`, and `deliver_count` to freeze. The counts are set per SOP and usually match. |
| Training and execution | Code version, prompt, 1:1 sampling of new and historical data, hyperparameters, backend, resources, frozen JobSnapshot, output region, and scheduling parameters. |

In `POST /runs`, `base_checkpoint_uri` identifies the checkpoint deployed in r1. The `config` also includes `source_data`, `deployment`, `collection_publications`, `base_datasets`, `output_root`, and the training and model contracts. Supply your own cloud resources, calibration, and training configuration.

```json
{
  "loop_mode": "umi_native", "model_type": "umi-pi05",
  "training_robot_type": "umi",
  "readiness_gate": "deliver_ready",
  "deployment": {"kind": "collection_publication"},
  "collection_publications": {
    "umi-stack-cubes": {"sop_version": "1.0.0"}
  }
}
```

### 2.3 Packaging and Round Advancement

**Freeze and package.** The run must be `active`, deployment must be `serving`, the published task must match the model in use, and the round must have no packaging or training job. For every frozen SOP, check all three conditions:

1. `model_switch_status=SUCCESS` for the OOD model.
2. Collection is `CLOSED` and `completed_at` is set.
3. The local count of qualified episodes reaches `max(deliver_count, rollout_quota, published quota_target)`.

Counts are scoped by `run_id + source_model_version + sop_code + sop_version`. The platform's `quota_accepted_count` tracks accepted collections. Use the cloud `deliver_ready` count for freezing and wait if episodes are still processing. The current workflow has no separate `eval` step or automatic model-metric gate.

Once the conditions pass, the controller pins dataset members and processing versions and creates packaging jobs. It creates training only after every SOP package is published and ready.

**Advance after training.** Once training is complete, the model URI is saved, the model identity matches, and the frozen inputs are complete, the controller submits `round_advance`. The Metadata API revalidates these conditions and the active run in a transaction and records `from_round` and `to_round`. An identical retry returns the existing event. The next poll sees the new round and its starting model.

For r1, deploy the base model, collect and process data, freeze and package the r1 data, train and save model r1, then record r1 → r2. Round r2 deploys model r1. The controller waits for running training or retries the existing job on failure.

Each tick takes one orchestration action. Network requests and jobs may resolve over multiple ticks.

```python
run, facts = metadata.read_run_and_round_facts(run_id)
if run.status == "paused":
    observe_existing_publications_only()
elif run.status == "active":
    if facts.train_done:
        metadata.record_round_advance(run_id, facts.round, facts.round + 1)
    elif facts.train_exists:
        wait_for_current_train()             # Retry the existing job on failure
    elif facts.all_packages_ready:
        metadata.create_step(run_id, kind="train")
    elif not facts.deploy_serving:
        reconcile_model_and_collection_publication()
    elif not facts.collection_and_data_ready:
        poll_collection_and_wait_for_data()
    elif not facts.deliver_started:
        metadata.prepare_deliveries(run_id, round=facts.round)
    else:
        wait_for_current_packages()
# Configuration arguments omitted. Write endpoints revalidate identity, inputs, quotas, and retries.
```

### 2.4 Controller and Metadata API

| Stage | Endpoint | Data exchanged |
| --- | --- | --- |
| Read round state | `GET /runs/{id}/step-states`, `/current-train`, `/deploy` | Job state, current model and version, and in-flight and current deployments. The controller derives the round. |
| Store desired deployment and acknowledgments | `POST /deploy-states/{step_id}`, `POST /deploy-states/{step_id}/collection-status` | Store `revision` and `desired` first, followed by per-SOP publication observations. |
| Finalize deployment | `POST /steps/{step_id}/deploy-finalize` | `output_uri` identifies the deployed checkpoint. The model identity matches the published task. A confirmed model switch makes it `serving`. |
| Check data readiness | `GET /runs/{id}/rollout-readiness?smv=base` | Per-SOP ready, in-flight, dead, and shortfall counts for the model used in collection. Ready is the count eligible for freezing. |
| Freeze and create deliveries | `POST /runs/{id}/deliveries/prepare` | `round`, `source_smv`, and `counts` pin members, builds, labels, and round inputs and create packaging jobs. |
| Create and read training | `POST /steps`, `GET /runs/{id}/train-inputs` | Create `kind=train`. Read static SFT and previously frozen DAgger dataset pointers. |
| Advance after training | `POST /events`, `GET /runs/{id}/round-advances` | Send `action=round_advance`, `entity_type=run`, and the run ID as `entity_id`. Supply integer `from_round` and `to_round` in `detail`. The API verifies training, inputs, and model artifact before advancing. |

To freeze r1, package recordings from the selected base model for r1 training. `round=1` identifies r1. `source_smv` identifies the model used at capture time. The protocol uses `base` in r1 and the prior training output's version in later rounds.

```http
POST /runs/42/deliveries/prepare
Content-Type: application/json
```

```json
{"round": 1, "source_smv": "base", "counts": {"umi-stack-cubes": 20}}
```

The delivery worker claims `deliver`, reads `GET /steps/{id}/deliver-spec`, packages the frozen snapshot, and publishes it with `POST /steps/{id}/deliver-publish` and `/deliver-complete`. Once ready, the controller creates `train`. The training worker uses the frozen inputs and JobSnapshot, then calls `POST /steps/{id}/complete`:

```json
{
  "worker_id": "umi-train-01", "attempt": 1,
  "output_uri": "oss://example-model/run-42/r1/checkpoint/",
  "image_digest": "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "detail": {"model_name": "umi-pi05", "model_version": "r1"},
  "inputs": [4001], "flip_current": true
}
```

The completion report records the model and input lineage. The controller then submits round advancement, for example r1 → r2:

```http
POST /events
Content-Type: application/json
```

```json
{
  "action": "round_advance",
  "entity_type": "run",
  "entity_id": 42,
  "actor": "loop-controller",
  "detail": {"from_round": 1, "to_round": 2}
}
```

After advancement, `GET /runs/42/current-train` returns the reference for r2, which uses model r1. The API returns 409 if training is incomplete, the artifact is missing, the model identity differs, or the request conflicts with the current round. Repeated `from_round` and `to_round` values return the existing event.

### 2.5 Publishing and Recovery

The controller stores each SOP's full request in `deploy_states.desired`, then calls the collection platform. It saves the returned `publication_id`, polls it, and writes observations to Metadata. See Section 4 for the protocol. All SOPs must confirm the model switch before deployment becomes `serving`. Once collection closes and data meets the quota, the controller freezes and packages it. Successful training lets the controller advance and publish the new model and collection tasks.

Start with one controller replica. Recover from the database after a restart. Retry with the original frozen request and exact model. Matching freeze requests return the existing result. Reject conflicting parameters. On a `FAILED` model switch, Metadata saves the evidence and pauses the run in one transaction. While paused, the controller only polls existing publications. An operator restores `active` after resolving the failure.

## 3 Upload Intake and UMI Data Processing

### 3.1 Register Raw Assets

Upload the complete recording to object storage before registering it. The HTTP request carries metadata and a URI. A successful response returns 200 with `episode_uid` and `status`. A matching workflow creates a `convert` job.

Inputs include PICO and left/right UMI video, frame timestamps, pose, gripper and tactile CSVs, and camera calibration. A versioned schema fixes filenames and CSV columns.

```text
episode_001/
  manifest.json              # Current layout
  pico/                      # Video, frame timestamps, pose, camera parameters, clock_raw
  left_umi/                  # Left wrist video, timestamps, gripper, two tactile channels
  right_umi/                 # Right wrist video, timestamps, gripper, two tactile channels
  *_CameraParams.txt         # One wrist calibration input format
# Legacy layout without a manifest: PICO / UMI_Left / UMI_Right
```

The following `POST /api/episodes/register` example uses the full episode root as `raw_uri` and the actual UMI kit ID as `robot_id`.

```json
{
  "episode_id": "episode_20261130_100000_100030",
  "robot_type": "umi", "robot_id": "KIT-UMI-EXAMPLE-01",
  "collection_method": "dagger", "domain": "real", "provenance": "qy",
  "run_id": 42, "source_model_version": "base",
  "sop_code": "umi-stack-cubes", "sop_version": "1.0.0",
  "raw_uri": "oss://example-raw/kit-01/episode_001/",
  "raw_region": "cn-beijing",
  "start_time": 1796004000.0, "end_time": 1796004030.0,
  "operation_outcome": "success",
  "dagger_ood_type": "policy", "dagger_ood_unix_ms": 1796004010000,
  "status": "on_cloud_raw"
}
```

```json
{"episode_uid": 10001, "status": "on_cloud_raw"}
```

Retries reuse the natural key `robot_type + robot_id + episode_id + collection_method + domain + provenance`. Bind `run_id` and `source_model_version` together on first registration. Late uploads keep the model used at capture. The first registration requires `start_time` in Unix seconds.

Send the two OOD fields together. The type is `policy`, `advantage`, or an empty string. The timestamp is a positive int64 in Unix milliseconds. Missing fields mean unknown. Omit the legacy `ood_type` and preserve the original OOD facts on retries. Invalid types or combinations return 400/422. Downstream processing verifies video integrity and quality after registration.

### 3.2 Episode Processing Workflow

```mermaid
%% figure:processing
flowchart TB
    A["1. Convert data<br/>Align timestamps and process wrist poses"] --> B["2. Transcode video<br/>Create review proxies"]
    B --> C["3. Automated QC<br/>Stop downstream work on rejection"]
    C --> D["4. Pre-label valid segments<br/>Use motion and gripper changes"]
    C --> E["5. Manual conversion QC"]
    D --> E
    E --> F["6. Review conversion QC"]
    D --> G["7. Refine valid segments manually"]
    G --> H["8. Manual valid-segment QC"]
    H --> I["9. Review valid-segment QC"]
    F --> READY["Qualified data pool<br/>Both review branches pass"]
    I --> READY
```

Figure 3. The current `deliver_valid_seg` workflow has nine steps. Step 5 depends on steps 3 and 4. Conversion QC and valid-segment review run in parallel. The diagram omits failure, rework, and retry paths.

The conversion worker parses the raw layout, corrects timestamps, fills short gaps, fuses wrist poses, and aligns streams to PICO exposure timestamps. It exports 30 fps LeRobot data, calibration, and a conversion QC report. Transcoding produces proxy videos. Automated QC uses conversion evidence and capture metadata. Rejected episodes stop here. A successful conversion still requires QC.

Pre-labeling uses wrist motion and gripper changes to identify active training intervals. Manual refinement is followed by QC and review. Both review branches must meet the freeze rules for an episode to reach `deliver_ready`. Policy handles jobs outside the review sample. By default, conversion QC, manual refinement, and valid-segment QC cover all episodes, with 5% sampled for review. The frozen policy determines the actual rates.

Each box is a worker or manual review station that claims, executes, and reports a job. The Metadata API checks dependencies and dispatches downstream work after completion. Periodic reconciliation picks up missed transitions. The controller reads qualified episode counts.

### 3.3 Processed Data Format

Each episode is LeRobot v3.0 at 30 fps. Parquet stores scalar data, MP4 stores video from the three cameras, and JSON stores labels and QC evidence.

| Field | Type and contents |
| --- | --- |
| `observation.state` | `float32[791]` with 7 values for the main camera pose, 7 per wrist, 2 gripper values, and 768 values across four tactile channels. |
| `action` | `float32[2]` with left and right gripper `real_distance` in millimeters. |
| `observation.images.pico` | PICO left-eye RGB video. |
| `observation.images.left` / `right` | Left and right wrist RGB video, one stream each. |
| Pose convention | `[x,y,z,qx,qy,qz,qw]` with position in meters and quaternions in `xyzw` order. The build includes calibration and the coordinate frame graph. |
| `valid_seg` | Contiguous valid and invalid segments covering the full episode. Intervals are `[start_frame_index, end_frame_index)` and define `valid_range`. |

```text
<episode>/v1/
  lerobot/
    meta/info.json           # Features, frame count, and dataset details
    meta/episodes/...parquet
    data/chunk-000/file-000.parquet
    videos/<image_key>/chunk-000/file-000.mp4
    annotations/valid_seg_<epidx>_<method>_v<N>.json
  canonical/                 # Schema, coordinate frame graph, and camera calibration
  quality_checks/            # Conversion and label QC reports
  pipeline/                  # Versioned execution records
```

In this 900-frame example, `[60,840)` is active and the leading and trailing intervals are invalid. Segments cover the full episode without gaps. `valid_range` summarizes the valid intervals. The file records timestamps, frame rate, and labeling method so training samples the same timeline.

```json
{
  "version": "1.0.0",
  "metadata": {
    "robot_type": "umi", "frame_count": 900, "fps": 30,
    "episode_start_time": 1796004000.0,
    "episode_end_time": 1796004029.9666667
  },
  "segments": [
    {"start_frame_index": 0, "end_frame_index": 60, "valid": false},
    {"start_frame_index": 60, "end_frame_index": 840, "valid": true},
    {"start_frame_index": 840, "end_frame_index": 900, "valid": false}
  ],
  "valid_range": {
    "start_frame": 60, "end_frame": 840,
    "start_time_abs": 1796004002.0, "end_time_abs": 1796004027.9666667
  },
  "labeling_method": "auto_label",
  "labeling_updated_at": "2026-12-02T10:00:00+08:00"
}
```

### 3.4 Frozen Training Packages

The delivery worker pins episode membership, conversion builds, valid-segment versions, and checksums. It copies full episode directories into an episode farm, a directory of independent LeRobot episodes. It preserves Parquet, video, and labels, adds source metadata and a copy of the valid segments, and appends UIDs when episode names collide.

```text
dataset-r1/
  meta/episodes.json         # Members, relative directories, and label references
  snapshot.json              # Frozen snapshot
  _SUCCESS.json              # File manifest and verification marker, published last
  episode_001/
    data/  videos/  annotations/
    meta/info.json
    meta/source.json         # Run, source model, SOP, episode/build, and label
    meta/valid_seg.json       # Frozen valid-segment copy
    quality_checks/          # Preserve if present
```

A training input pointer includes `dataset_id`, `dataset_uri`, `run_id`, `task`, `target_training_round`, and `source_model_version`. Round r1 collects with the selected base model and creates Dataset r1 before training. Set `target_training_round=1` and record the base model identity in `source_model_version`.

```json
{
  "dataset_id": 501,
  "dataset_uri": "oss://example-delivery/run-42/dataset-r1/",
  "run_id": 42, "task": "umi-stack-cubes",
  "target_training_round": 1, "source_model_version": "base"
}
```

Training samples new DAgger data from the current round and historical data at 1:1. Historical data starts with static SFT data and adds data from completed DAgger rounds. The ratio applies to sampling regardless of the number of files in each group. After r1 training and advancement, r2 deploys the new model. Later rounds follow the same process.

The two raw `action` values are gripper distances. The training adapter constructs the model's 20-dimensional UMI end-effector actions. Delivery preserves full episodes and `valid_seg` without trimming at the OOD timestamp. To reproduce the paper's window from the OOD timestamp to the end, the training adapter selects that window and excludes stationary frames.

## 4 Distributed UMI Collection

### 4.1 Modules and Connections

The collection platform supports multiple UMI kits. It receives each round's model and SOP quotas, selects devices, and freezes task context. The inference and OOD service supports the devices. Raw recordings are aggregated and uploaded through the intake in Section 3.

```mermaid
%% figure:collection
flowchart TB
    P["Collection platform<br/>SOP, model identity, and device tasks"] -- "Reports collection status" --> C["Loop controller<br/>Updates the Metadata API"]
    P --> SERVER["Model inference and OOD service"]
    SERVER --> U1[UMI device 1]
    SERVER --> U2[UMI device 2]
    SERVER --> U3[UMI device 3]
    SERVER --> U4[UMI device 4]
    SERVER --> U5["UMI device 5 · …"]
    U1 -.-> RAW[Aggregate raw recordings]
    U2 -.-> RAW
    U3 -.-> RAW
    U4 -.-> RAW
    U5 -.-> RAW
    RAW -.-> CLOUD["Cloud intake and processing · Section 3"]
```

Figure 4. Collection status passes from the platform through the controller to the Metadata API. The five devices and ellipsis illustrate distributed collection at scale.

Each recording retains the actual kit ID, run ID, source model, and SOP version. Quotas aggregate by SOP, while device identity stays with each episode. Device recording, uploading, and the server are replaceable modules outside this guide's scope.

### 4.2 Publish Models and Collection Tasks

The controller uses `COLLECTION_BASE_URL/collection/v2`. A successful `POST /password-sessions` returns 201, a `collection_session` cookie, and an `X-CSRF-Token`. Write requests carry the cookie, CSRF token, and `Origin`. Read requests carry the cookie. On 401, log in again and retry once. Store account credentials in your own secret configuration.

Example `POST /umi-dagger/publications` payload. The UUIDs identify existing platform tasks, requirements, capture guides, asset specifications, organizations, and collector tags.

```json
{
  "run_id": 42, "source_model_version": "base",
  "sop_code": "umi-stack-cubes", "sop_version": "1.0.0",
  "quota_target": 20,
  "model_path": "oss://example-model/base/epoch_4/",
  "task_id": "00000000-0000-4000-8000-000000000011",
  "requirement_id": "00000000-0000-4000-8000-000000000012",
  "capture_guide_version_id": "00000000-0000-4000-8000-000000000013",
  "asset_spec_version_id": "00000000-0000-4000-8000-000000000014",
  "owner_organization_id": "00000000-0000-4000-8000-000000000015",
  "target_scope": {"collector_tags": ["00000000-0000-4000-8000-000000000016"]}
}
```

Creation returns 201. Identical retries return 200. The idempotency key is `run_id + source_model_version + sop_code`. Changed parameters for the same key return 409. Use an exact checkpoint URI in `model_path`. The original repository uses fixed enterprise platform bindings. An independent deployment supplies its own bindings, validation rules, and resource IDs.

### 4.3 Report Collection and Model Switch Status

`GET /publications/{publication_id}` returns platform status. `CLOSED` marks the end of collection. Cloud processing proceeds independently. `FAILED` requires `model_switch_log`. The field is `null` in other states.

```json
{
  "publication_id": "00000000-0000-4000-8000-000000000002",
  "status": "CLOSED", "quota_target": 20, "quota_accepted_count": 20,
  "completed_at": "2026-12-02T10:00:00+08:00",
  "model_switch_status": "SUCCESS", "model_switch_log": null
}
```

`model_switch_status` is `UNKNOWN`, `SWITCHING`, `SUCCESS`, or `FAILED`. The controller wraps the observation as `{sop_code, publication}` and calls `POST /deploy-states/{step_id}/collection-status`. The API checks the frozen task identity and saves the status. The controller relays all platform observations to the Metadata API.

The primary device controller reports model service status with `POST /collection/v2/sessions/{session_id}/dagger-model-status`.

```json
{
  "event_id": "00000000-0000-4000-8000-000000000021",
  "sequence": 1,
  "terminal_id": "00000000-0000-4000-8000-000000000022",
  "control_revision": "00000000-0000-4000-8000-000000000023",
  "state": "running", "error": ""
}
```

`sequence` is a strictly increasing positive integer. `terminal_id` and `control_revision` identify the authorized controller for the session. `state` is `unknown`, `starting`, `running`, or `failed`. Only `failed` can include a nonempty `error`. Success returns `accepted` and `dagger_model_status`. An older sequence returns `accepted=false`. Reusing a sequence with different content returns 409. The platform derives publication `SUCCESS` or `FAILED` from `running` or `failed` evidence that matches the frozen context. The online observation is valid for 90 seconds. A switch times out if `starting` is unresolved after 300 seconds.

<!-- pagebreak -->

### 4.4 Minimum Setup and Integration Order

1. Set up PostgreSQL, the Metadata API, and object storage. Configure one UMI SOP, a versioned nine-step workflow, and conversion, segmentation, and QC recipes.
2. Prepare one kit and an inference/OOD server that exposes model identity. Connect task publishing, device status, raw aggregation, and upload registration.
3. Start the conversion, transcoding, automated QC, and valid-segment pre-labeling workers and manual review stations. Verify that one real episode reaches `deliver_ready`.
4. Prepare an SFT checkpoint, static SFT dataset, training contract, and resources. Create the run and start one controller replica, the delivery worker, and the training worker.
5. With one SOP, run r1 from base model deployment through collection, processing, freezing, packaging, training, and advancement. Run r2 with the model trained in r1. Then add kits and SOPs and check retries, restart recovery, late reports, and pausing after a failed model switch.

The required algorithm assets include wrist pose fusion and calibration, conversion and schema definitions, valid-segment rules, QC settings, the training adapter, and model `norm_stats`. Mock uploads, training, or publication exercise orchestration. An end-to-end run also verifies real artifacts and device model identity.

Implementation references for `prime-data` commit `64b63b2bc43a`, checked on December 2, 2026.

- `src/metadata/{api,orm,planner,claim}.py`
- `src/dagger/services/{loop_controller,round_view,umi_collection_deploy}.py`
- `src/dagger/adapters/umi_collection_client.py`
- `src/delivery/umi_native_dataset_builder.py`
- `src/collection_v2/dagger_model_status.py`
- `config/application/workflows/workflows.yaml`

The public Metadata API documentation and the detailed UMI Online DAgger documentation package cover additional fields, migrations, and completion protocols.

<!-- pagebreak -->

## Appendix A. Core Tables and Fields

This appendix details the relationships in Section 1.2. PostgreSQL uses `bigint` for entity IDs and `jsonb` for configuration and snapshots. The tables omit some display, statistics, and general timestamp fields. Registration, freeze, and completion APIs enforce required fields even when the database allows nulls.

### A.1 DAgger Runs (`dagger_runs`)

Each row represents one run with multiple rounds.

| Field | Type | Purpose |
| --- | --- | --- |
| `run_id` | bigint | Primary key linking episodes, datasets, and orchestration jobs to the run. |
| `name` | varchar | Unique run name. |
| `owner`, `owner_principal_id` | varchar | Creator name and stable principal ID. |
| `status` | varchar | `active`, `paused`, `completed`, or `aborted`. The controller advances active runs only. |
| `base_checkpoint_uri` | text | Selected base checkpoint used for r1 deployment. |
| `config` | jsonb | SOPs, quotas, model contract, sampling, and execution settings. The create API stores `rollout_quota` and `deliver_count` together in `initial_ratio_plan`. |
| `notes` | text | Run notes. |

### A.2 Uploaded Episodes (`episodes`)

Each row represents a recording. Intake stores its run, device, and source model. Job results determine processing status.

| Field | Type | Purpose |
| --- | --- | --- |
| `episode_uid` | bigint | Primary key for the recording. |
| `episode_id` | varchar | Device-generated recording or directory name. |
| `robot_type`, `robot_id` | varchar | Collector type and actual UMI kit identity. |
| `collection_method`, `domain`, `provenance` | varchar | Collection method, real or simulated domain, and data origin. Together with collector type, device ID, and episode name, they form the six-field natural key. |
| `run_id` | bigint | Foreign key to `dagger_runs`. |
| `source_model_version` | varchar | Model actually used at capture, preserved for late uploads. |
| `sop_code`, `sop_version` | text / varchar | Capture SOP and version. |
| `raw_uri`, `raw_region` | text / varchar | Raw recording directory URI and storage region. |
| `status` | varchar | Episode lifecycle summary. Processing and quality state derive from `steps`. |
| `current_convert_step_id` | bigint | Foreign key to the current conversion job and its output. |
| `work_chains` | jsonb | Workflow snapshot frozen at registration or replanning. |
| `start_time`, `end_time` | floating point | Raw recording start and end in Unix seconds. |
| `operation_outcome`, `extra` | varchar / jsonb | Capture outcome and additional frozen capture facts. `extra` stores UMI OOD information. |

### A.3 Shared Jobs (`steps`)

Each row represents one job. Episode processing and run orchestration share the table and use different owner fields.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Primary key for the job. |
| `episode_uid` | bigint | Foreign key to `episodes` for episode processing. `run_id` is null. |
| `run_id` | bigint | Foreign key to `dagger_runs` for orchestration. `episode_uid` is null. |
| `kind` | varchar | Job type, such as `convert`, `label:auto:valid_seg`, `deliver`, `train`, or `deploy`. |
| `version` | integer | Processing or training job version. Deployment has no separate round field. |
| `status`, `is_current` | varchar / boolean | Execution status and current-job flag. Deployment may be `serving`. |
| `output_uri`, `output_region` | text / varchar | Artifact URI and region for conversions, labels, packages, or models. |
| `claimed_by`, `claimed_at` | varchar / timestamp | Worker identity and claim time. API requests identify the worker as `worker_id`. |
| `lease_expires_at`, `retry_count` | timestamp / integer | Lease expiry and attempt count used to reject stale reports. |
| `result`, `last_error` | varchar / text | Quality result and execution error. Successful execution and passing QC are separate. |
| `job_snapshot_digest` | varchar | Immutable digest of the frozen job snapshot once bound. |
| `extra`, `git_sha` | jsonb / varchar | Additional records, including workflow bindings and QC evidence, and the code revision. |

A claim pins the execution configuration. Reprocessing creates a new job version and preserves the previous job and artifact references.

### A.4 Job Dependencies (`step_inputs`)

Each row links a job to the upstream job whose output it consumes. The two columns form the primary key.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Foreign key to the consuming job in `steps`. |
| `input_step_id` | bigint | Foreign key to the upstream job in `steps`. |

Training job 5001 consumes packaging job 4001 via `{step_id:5001, input_step_id:4001}`. Deployment job 6001 consumes the resulting model via `{step_id:6001, input_step_id:5001}`. A job cannot depend on itself.

### A.5 Conversion Artifacts (`convert_builds`)

Each row adds one conversion job's artifact metadata. The linked `steps` row stores the version and URI.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Primary key and foreign key to the `convert` job. |
| `frame_count` | integer | Output frame count. |
| `start_time`, `end_time`, `duration_s` | floating point | Converted time range and duration. |
| `lerobot_format_version` | varchar | Output format version, such as v3.0. |
| `build_bytes` | bigint | Output size in bytes. |
| `parent_build_id` | bigint | Source or superseded conversion job for reprocessing lineage. |
| `extra` | jsonb | Additional output metadata such as frame rate and encoding. |

### A.6 Label Results (`label_results`)

Each row adds metadata for one labeling job. The linked job stores the valid-segment file URI. QC and review use their own jobs.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Primary key and foreign key to the labeling job. |
| `label_type` | varchar | Label type, typically `valid_seg`. |
| `producer` | varchar | Production method, such as automated or manual labeling. |
| `annotator`, `annotated_at` | varchar / timestamp | Annotator and time. |
| `extra` | jsonb | Additional labeling records. The job version identifies the label version. |

### A.7 Round Datasets (`datasets`)

Each row defines a dataset version for one SOP in a run. Frozen rows preserve selection rules and version references. The packaging job generates the physical package.

| Field | Type | Purpose |
| --- | --- | --- |
| `dataset_id` | bigint | Primary key for the dataset. |
| `run_id` | bigint | Foreign key to the DAgger run. Required for this pipeline's round datasets. |
| `name` | varchar | Dataset name identifying the SOP. |
| `version` | varchar | String version tag. |
| `status` | varchar | `draft` or `frozen`. |
| `recipe` | jsonb | Frozen selection criteria, source model, label references, and related recipe data. |
| `splits`, `created_by` | jsonb / varchar | Split definitions and creator. |

### A.8 Dataset Members (`dataset_members`)

Each row selects one episode and one conversion build. Dataset and episode IDs form the primary key.

| Field | Type | Purpose |
| --- | --- | --- |
| `dataset_id` | bigint | Foreign key to `datasets`. |
| `episode_uid` | bigint | Foreign key to the selected `episodes` row. |
| `build_step_id` | bigint | Foreign key to the pinned conversion job in `steps`. |
| `split` | varchar | Split such as `train`, `val`, or `test`. |

The frozen recipe and snapshot store valid-segment label references. A member row has no `label_step_id` column. Reproducibility requires pinning membership, conversions, and labels.

### A.9 Delivery Details (`deliveries`)

Each row identifies the frozen dataset and destination for one delivery job. The corresponding `steps.output_uri` stores the package URI.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Primary key and foreign key to the `deliver` job. |
| `mode` | varchar | `release` or `export`. Round datasets use `release`. |
| `dataset_id` | bigint | Foreign key to the dataset version being packaged. |
| `target` | text | Delivery target or downstream use. |
| `extra` | jsonb | Packaging and publication records. |

### A.10 Training Details (`training_runs`)

Each row adds details for one training job. `step_inputs` records dependencies and `steps` stores the model URI.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Primary key and foreign key to the `train` job. |
| `model_name`, `model_version` | varchar | Model name and output version. |
| `config` | jsonb | Training configuration, hyperparameters, and recipes for reproduction. |
| `metrics` | jsonb | Training metrics. |
| `notes` | text | Training notes. |

### A.11 Deployment Details (`deploy_states`)

Each row adds details for one deployment job. The controller reconciles desired deployment and platform observations to track model switches and collection.

| Field | Type | Purpose |
| --- | --- | --- |
| `step_id` | bigint | Primary key and foreign key to the `deploy` job. |
| `target` | text | Deployment target. |
| `revision` | varchar | Desired deployment revision used to verify identity. |
| `phase` | varchar | Queryable deployment phase. |
| `desired` | jsonb | Full desired state, including model, SOP quotas, and collection publication requests. |
| `status` | jsonb | Platform observations written by the controller, including each SOP's publication ID, model switch, and collection completion. |
| `policy` | jsonb | Deployment policy. |

The platform's `publication_id` is an external UUID stored in the protocol and JSON records. Local run and job IDs are integers.

### A.12 Round Advancement and Audit Events (`events`)

Each row is an operation or state event. Append-only history supports recovery and failure tracing.

| Field | Type | Purpose |
| --- | --- | --- |
| `event_id`, `ts` | bigint / timestamp | Event primary key and time. |
| `actor` | varchar | Operator, controller, or worker identity. |
| `action` | varchar | Operation such as `round_advance` or `tick_error`. |
| `entity_type`, `entity_id` | varchar / bigint | Target entity. Run events use `run` and the run ID. `entity_id` is a polymorphic reference. |
| `request_id` | varchar | Groups events from one request and can store its UUID. |
| `detail` | jsonb | Advancement context, state changes, and failure evidence. |

### A.13 Relationships and Consistency

**Runs and rounds.** Stored `round_advance` events derive the current round from r1 without a separate round table. The training job version matches its round. The sequence is deployment, collection and processing, freezing and packaging, training, then advancement. Round r1 deploys the selected base model. The advancement API verifies successful training, complete frozen inputs, and model identity. Identical `from_round` and `to_round` retries return the existing event.

**Episode identity.** The combination of `robot_type`, `robot_id`, `episode_id`, `collection_method`, `domain`, and `provenance` is unique. Duplicate registrations reuse the episode. The first DAgger binding fixes the run and source model.

**Job ownership.** `steps.episode_uid` and `steps.run_id` are mutually exclusive. Episode processing sets the former and orchestration sets the latter. Detail tables link one-to-one by `step_id` and share the job's artifact URI.

**Current versions.** Allow at most one current job per episode and kind and one current orchestration job per run and kind. Job versions are unique and duplicate `pending` or `running` dispatch is constrained. Distinct SOPs can have parallel `deliver` jobs.

**Dataset freezing.** `datasets` has a unique `(run_id, name, version)` key. `dataset_members` uses `(dataset_id, episode_uid)` as its primary key. Each dataset has at most one `release` delivery. Use transactions, unique constraints, and application-level idempotency for round freezing. Identical retries return the existing result. Reject changes to the source model, counts, or other frozen parameters.

**Dependencies and deletion.** `step_inputs` makes `(step_id, input_step_id)` unique and forbids self-reference. The application checks for cycles. Most business foreign keys use `RESTRICT` to protect the lineage of frozen datasets and training inputs when deleting runs, episodes, or jobs.
