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
- [Getting Started](#getting-started)
  - [1. Clone Repository](#1-clone-repository)
  - [2. Download Model Weights](#2-download-model-weights)
  - [3. Setup Inpainting Server](#3-setup-inpainting-server)
  - [4. Setup Unity Project](#4-setup-unity-project)
- [Server Setup (Docker)](#server-setup-docker)
- [Experiment Procedure](#experiment-procedure)
- [Notes](#notes)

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

## Getting Started

Follow these steps to run the project after cloning from GitHub.

### 1. Clone Repository

```bash
git clone https://github.com/[your-username]/HapticRetargeting-MLInpaint.git
cd HapticRetargeting-MLInpaint
```

### 2. Download Model Weights

**Model weights are not included in the repository due to large file size.**

Download the following files and place them in `InpaintServer/PC_Inpaint/weights/`:

| File | Size | Description |
|------|------|-------------|
| `rtmdet-ins_s_arm_only_backbone.engine` | ~50-200 MB | TensorRT engine for inference |
| `rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth` | ~50-100 MB | PyTorch checkpoint |

**Download Links:**
- 🔗 [Google Drive](https://drive.google.com/file/d/1iqHqE16JbMMSJXCXqMY13ObyCbBERY5S/view?usp=drive_link) - Download `model_weights.zip` (92.92 MB)

**Expected directory structure after download:**
```
InpaintServer/PC_Inpaint/weights/
├─ rtmdet-ins_s_arm_only_backbone.engine
└─ rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/
   └─ best_coco_segm_mAP_epoch_10.pth
```

### 3. Setup Inpainting Server

**Option A: Docker (Recommended)**

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop) with NVIDIA GPU support
2. Build the Docker image:
   ```bash
   docker build -t rtmdet-inpaint-server:latest -f InpaintServer/docker/Dockerfile .
   ```
3. Run the server:
   ```bash
   # Windows PowerShell
   docker run --gpus all `
     -p 5566:5566 `
     -v "${PWD}\InpaintServer\PC_Inpaint\weights:/models" `
     --name inpaint-server `
     rtmdet-inpaint-server:latest

   # Linux/Mac
   docker run --gpus all \
     -p 5566:5566 \
     -v "$(pwd)/InpaintServer/PC_Inpaint/weights:/models" \
     --name inpaint-server \
     rtmdet-inpaint-server:latest
   ```

### 4. Setup Unity Project

1. Install Unity **6000.2.10f1** from [Unity Hub](https://unity.com/download)
2. Open the project root in Unity Hub
3. Let Unity resolve packages from `Packages/manifest.json`
4. Open scene from `Assets/HMD_Inpaint/Scenes/`
5. Configure XR headset and trackers in SteamVR
6. Press Play to start

> **Note**: Some Unity packages are fetched from Git URLs. Ensure your environment can access them.

## Server Setup (Docker)

### Prerequisites
- Docker with NVIDIA GPU support ([nvidia-docker](https://github.com/NVIDIA/nvidia-docker))
- Model weights prepared in `InpaintServer/PC_Inpaint/weights/`:
  - `rtmdet-ins_s_arm_only_backbone.engine` (TensorRT engine)
  - `rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth`

### Build Docker Image
```bash
# From project root
docker build -t rtmdet-inpaint-server:latest -f InpaintServer/docker/Dockerfile .
```

### Run Server Container
```bash
docker run --gpus all \
  -p 5566:5566 \
  -v "$(pwd)/InpaintServer/PC_Inpaint/weights:/models" \
  --name inpaint-server \
  rtmdet-inpaint-server:latest
```

**Parameters:**
- `--gpus all`: Enable GPU access for TensorRT inference
- `-p 5566:5566`: Map container port to host (Unity connects to `localhost:5566`)
- `-v`: Mount local weights directory to `/models` in container
- `--name`: Container name for easy management

**Container Management:**
```bash
# Stop server
docker stop inpaint-server

# Start existing container
docker start inpaint-server

# View logs
docker logs -f inpaint-server

# Remove container
docker rm inpaint-server
```


## Experiment Procedure

For detailed experiment protocol, questionnaires, and data collection procedures, see:
- 📄 [EXPERIMENT_PROCEDURE.md](EXPERIMENT_PROCEDURE.md)

## Notes

- **Model Weights**: Not included in Git repository. Download separately (see [Getting Started](#getting-started))
- **Docker Image**: Build locally or pull from Docker Hub (if published)
- **Hardware Requirements**: NVIDIA GPU required for TensorRT inference
- **Unity Version**: Must use exactly `6000.2.10f1` for package compatibility

## Citation

If you use this project in your research, please cite:

```bibtex
@mastersthesis{yourname2026haptic,
  title={Haptic Retargeting in AR with ML-based Inpainting},
  author={Your Name},
  year={2026},
  school={Your University}
}
```

## License

This project is for academic research purposes.

