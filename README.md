<div align="center">

# SteerUMI

### Robot-Free Human-in-the-Loop Post-Training on Distributed UMI Devices

[![Paper](https://img.shields.io/badge/arXiv-2611.35507-b31b1b.svg)](https://arxiv.org/abs/2611.35507) [![Code](https://img.shields.io/badge/GitHub-Code-black.svg?logo=github)](https://github.com/QyroTech/steerumi) [![Project Page](https://img.shields.io/badge/Project-Page-orange.svg)](https://qyrotech.github.io/steerumi-website/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

</div>

<div align="center">
  <img src="assets/overview.jpg" width="100%" alt="Distributed UMI operators collect demonstrations with OOD detection and AR guidance. The plots show policy improvement over successive training rounds.">
  <br>
  <em>Distributed UMI collection with AR-guided corrections and iterative policy improvement.</em>
</div>

## About

SteerUMI uses distributed handheld UMI devices to collect corrective demonstrations for embodied policies without physical robot rollouts during collection.

<div align="center">
  <img src="assets/cloud-edge-architecture.jpg" width="100%" alt="Cloud inference, timestamp-aligned edge OOD detection, and iterative DAgger training">
</div>

## News

- **[2026-12-07]** SteerUMI [code](https://arxiv.org/abs/2611.35507) released.
- **[2026-11-26]** The SteerUMI technical report was posted to [arXiv](https://arxiv.org/abs/2611.35507).

## Contents

- [Results](#results)
- [Cloud](#cloud)
- [Edge](#edge)
- [Online DAgger](#online-dagger-system)
- [Quick start](#quick-start)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## Results

With the same number of training episodes per round, SteerUMI improved the final-round
Task Progress Score (TPS) by **28.6% on average** relative to conventional UMI collection
across five real-world bimanual tasks.

<div align="center">
  <img src="assets/main-results.jpg" width="100%" alt="Task Progress Score by round for five tasks, comparing SteerUMI with conventional UMI collection">
  <br>
  <em>Both methods start from the same base policy.</em>
</div>

## Cloud (NVIDIA H20)

### Server

The [synchronization server](cloud/server/) receives live head, left-wrist, and right-wrist WebSocket streams. It groups connections by kit ID and aligns frames by exposure timestamps from a common clock domain. Inference workers subscribe to the aligned stream. The room's control connection receives alignment status and relay-compatible predictions.

### Inference

The [inference service](cloud/inference/) reads aligned observations from the server. Its streaming adapter prepares wrist images and state for the bimanual π0.5 policy and packages sampled action chunks. Each prediction carries the source observation timestamp for alignment on the edge.

## Edge (PICO 4 Ultra)

### Streaming

The device client sends live observations to the cloud relay and receives policy predictions. Recording uploads run asynchronously. The [streaming components](edge/streaming/) provide C# HTTP transport and resumable multipart uploads for episode archives in object storage. The host application handles camera capture and live WebSocket send and receive.

### Detection

The [detection module](edge/detection/) contains the Kotlin prediction decoder and out-of-distribution (OOD) detector. The device uses the source timestamp to align actions that the operator has already taken with the corresponding prefixes of the policy predictions. The detector compares that disagreement with the spread of the candidate trajectories using an energy score. When the score exceeds the configured threshold, the headset can show AR guidance.

## Online DAgger System

The [Online DAgger guide](online_dagger/UMI_Online_DAgger_Architecture_and_Setup.md) describes how to build the automated training loop. The production training and orchestration implementation is outside this release.

<div align="center">
  <img src="online_dagger/assets/controller.png" width="480" alt="Five-stage Online DAgger loop from deployment to collection, packaging, training, and round advancement">
  <br>
  <em>Each round trains on newly collected and historical data, then deploys the updated policy.</em>
</div>

1. **Set up metadata and storage.** Run a Metadata API backed by PostgreSQL and store recordings, processed episodes, frozen datasets, and checkpoints in object storage.
2. **Deploy and collect.** Start with a supervised fine-tuning (SFT) checkpoint. Publish its version and collection tasks to each kit. Align, convert, annotate, and review uploaded episodes.
3. **Freeze and package.** After collection closes and enough episodes pass quality checks, pin the episode and annotation versions and package the training inputs.
4. **Train and redeploy.** Sample new DAgger data and historical data at 1:1. The historical pool includes static SFT demonstrations and completed DAgger rounds. Record the new checkpoint after successful training, then deploy it for the next round.

## Quick start

Run the CPU demo from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
PYTHONPATH="$PWD/cloud" uv run --locked --python 3.11 python -m server.examples.cpu_demo
```

The demo aligns three synthetic frames and checks that a synthetic prediction marker reaches the control socket. To run the local server, initialize the configuration once and start the relay:

```bash
PYTHONPATH="$PWD/cloud" uv run --locked --python 3.11 python -m server.src --init-config
PYTHONPATH="$PWD/cloud" uv run --locked --python 3.11 python -m server.src
```

Initialization creates a private `cloud/server/.env`. By default, the relay listens on `127.0.0.1:8080` and aligned observations are available on `127.0.0.1:8766`. For model setup, see the [inference guide](cloud/inference/README.md).

## Citation

```bibtex
@misc{xu2026steerumirobotfreehumanintheloopposttraining,
      title={SteerUMI: Robot-Free Human-in-the-Loop Post-Training on Distributed UMI Devices},
      author={Jiafeng Xu and Qi Li and Xinke Chai and Xiurui Guo and Xiaoqi Li and Xuanming Cheng and Xiang Li and Shaowen He and Hongfei Niu and Bingye Chen and Songpeng Zhang and Yifan Yang and Qian Zhu and Ran Cheng and Hao Dong},
      year={2026},
      eprint={2611.35507},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.35507},
}
```

## License

SteerUMI is licensed under the Apache License 2.0. See [LICENSE](LICENSE).

## Contact
For questions about SteerUMI, email at <xujiafeng26@stu.pku.edu.cn> or <hao.dong@qiyuan-robot.com>.
