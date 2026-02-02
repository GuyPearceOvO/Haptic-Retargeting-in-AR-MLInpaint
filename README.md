# HapticRetargeting-MLInpaint

![Unity](https://img.shields.io/badge/Unity-6000.2.10f1-black?logo=unity)
![XR](https://img.shields.io/badge/XR-Meta%20Quest%203-1f6feb)
![Tracking](https://img.shields.io/badge/Tracking-Ultraleap%20IR170-6f42c1)
![Server](https://img.shields.io/badge/Server-RTMDet%20%2B%20OpenCV-0e8a16)

---

## Overview
This repository contains a Unity-based research system that combines **haptic retargeting** and **real-time inpainting**.  
Virtual and physical interactions are aligned while the user's real hand is removed from camera imagery using an RTMDet-based server, enabling controlled perception studies.

## Highlights
- Haptic retargeting toolkit for redirecting hand interactions to virtual targets.
- Real-time inpainting pipeline (RTMDet + OpenCV) via a local TCP server.
- System A / System B data capture and performance logging for experiments.
- Calibration tooling for tracker and hand alignment.
- Full experiment protocol and questionnaires in `EXPERIMENT_PROCEDURE.md`.

## Table of contents
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation (Unity)](#installation-unity)
- [Server (legacy, non-docker)](#server-legacy-non-docker)
- [Quick start (TBD)](#quick-start-tbd)
- [Experiment procedure](#experiment-procedure)
- [Notes](#notes)
- [License](#license)

## Project structure
```
HapticRetargeting-MLInpaint/
├─ Assets/
│  ├─ HMD_Inpaint/                # Core Unity scripts, prefabs, scenes
│  ├─ Samples/Masked Retargeting/ # Inpainting baseline (System A)
│  └─ SteamVR/                    # SteamVR SDK content
├─ InpaintServer/
│  ├─ RTMDet_Realtime/            # TCP inpainting servers
│  └─ PC_Inpaint/                 # RTMDet models, TRT/ONNX utilities
├─ ProjectSettings/               # Unity project settings
├─ Packages/                      # Unity package manifest
├─ EXPERIMENT_PROCEDURE.md        # Full experiment protocol (CN/JP/EN)
└─ Digest.pdf                     # Project digest/summary
```

## Architecture
- **Unity Client**: XR app, redirection logic, capture/logging utilities.
- **Python Server**: RTMDet-based segmentation + OpenCV inpainting over TCP.

## Requirements
**Hardware**
- Meta Quest 3 (or compatible XR headset)
- Ultraleap Stereo IR170
- VIVE Tracker 3.0 + Tracker 2018 (for hand/cube tracking)

**Software**
- Unity **6000.2.10f1** (see `ProjectSettings/ProjectVersion.txt`)
- Meta XR SDK, Ultraleap Tracking, OpenVR/SteamVR (Unity packages already referenced)
- Python environment for the inpainting server (conda recommended)

## Installation (Unity)
1. Install Unity `6000.2.10f1`.
2. Open the project root in Unity Hub.
3. Let Unity resolve packages from `Packages/manifest.json`.

> Note: Some Unity packages are fetched from Git URLs. Ensure your environment can access them.

## Server (legacy, non-docker)
**Temporary reference. This will be replaced by a Docker workflow.**  
Original command comes from `EXPERIMENT_PROCEDURE.md` and is provided here for convenience.

```bash
conda activate rtm_inpaint

cd InpaintServer/RTMDet_Realtime

python tcp_inpaint_server_subprocess.py \
  --engine ../PC_Inpaint/weights/rtmdet-ins_s_arm_only_backbone.engine \
  --config ../PC_Inpaint/config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py \
  --weights ../PC_Inpaint/weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth \
  --host 127.0.0.1 --port 5566 \
  --inference-width 384 --inference-height 288 --warmup
```

## Quick start (TBD)
The quick-start guide will be updated after the server is packaged as Docker.

