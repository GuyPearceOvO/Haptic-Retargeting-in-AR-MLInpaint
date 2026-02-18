# HapticRetargeting-MLInpaint

## Overview

This research realizes **1-to-N haptic feedback in Augmented Reality** — enabling users to perceive multiple distinct virtual objects using only a single physical prop, through **Haptic Retargeting**. A deep learning-based hand detection model (RTMDet) combined with real-time image inpainting seamlessly removes the user's real hand from the camera feed, creating the illusion of touching different virtual objects with one physical object.

**Keywords:** `Augmented Reality` · `Deep Learning` · `Image Processing`

---

## System Requirements

| Item | Requirement |
|------|-------------|
| OS | Windows 10/11 |
| GPU | NVIDIA GPU (required for TensorRT inference) |
| GPU Driver | Latest NVIDIA driver |
| Software | Docker Desktop, Unity Hub |
| Unity Version | **6000.2.10f1** (must match exactly) |
| Hardware | Meta Quest 3, Ultraleap Stereo IR170, VIVE Tracker 3.0 + Tracker 2018 |

---

## Project Structure

```
Haptic-Retargeting-in-AR-MLInpaint/
├── Assets/
│   ├── HMD_Inpaint/                # Core Unity scripts, prefabs, scenes
│   └── Samples/Masked Retargeting/ # Inpainting baseline (System A)
├── InpaintServer/
│   ├── RTMDet_Realtime/            # TCP inpainting server
│   ├── PC_Inpaint/                 # RTMDet models, TRT/ONNX utilities
│   └── docker/                     # Dockerfile and build configs
├── ProjectSettings/
├── Packages/
└── EXPERIMENT_PROCEDURE.md
```

> [!IMPORTANT]
> The `docker-deployment/` package (Docker image + model weights, ~11.5 GB total) is **not included in this repository** due to file size limits.  
> **Download it separately from Google Drive (see below).**

---

## Getting Started

### Step 1: Download the Docker Deployment Package

Download the `docker-deployment` folder from Google Drive:

🔗 **[Download docker-deployment (Google Drive)](https://drive.google.com/drive/folders/1T13ABNDzLlyXBQOBIEMQKw_R138t4xIz?usp=drive_link)**  
*(Contact [guypearce1015@gmail.com](mailto:guypearce1015@gmail.com) for access if the link is restricted)*

The package contains:
```
docker-deployment/
├── inpaint-server.tar          # Docker image (~11 GB)
├── weights/                    # Model weights (~575 MB)
│   ├── rtmdet-ins_s_arm_only_backbone.engine
│   └── rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/
│       └── best_coco_segm_mAP_epoch_10.pth
└── README.md
```

### Step 2: Install Docker Desktop

1. Download and install [Docker Desktop](https://www.docker.com/products/docker-desktop/)
2. Launch it and wait for the green **Engine running** status in the bottom-left

> [!IMPORTANT]
> Docker Desktop requires WSL2 backend (enabled by default during installation).

### Step 3: Import and Start the Inpaint Server

**Make sure Docker Desktop is running**, then open PowerShell inside the `docker-deployment` folder:

```powershell
# Import the Docker image (takes 5–15 minutes, no progress bar is normal)
docker load -i inpaint-server.tar

# Start the server
docker run --gpus all `
  -p 5566:5566 `
  -v "${PWD}\weights:/models" `
  --name inpaint-server `
  inpaint-server
```

On successful import you will see:
```
Loaded image: inpaint-server:latest
```

### Step 4: Open the Unity Project

1. Install [Unity Hub](https://unity.com/download) and add Unity **6000.2.10f1**
2. In Unity Hub → **Add project from disk** → select this repository folder
3. Wait for Unity to resolve all packages (may take 5–10 minutes on first open)
4. Open a scene from `Assets/HMD_Inpaint/Scenes/`
5. Connect Meta Quest 3, Ultraleap IR170, and VIVE Trackers
6. Press **Play**

---

## Contact

For questions or to request access to the Docker deployment package:  
📧 [guypearce1015@gmail.com](mailto:guypearce1015@gmail.com)