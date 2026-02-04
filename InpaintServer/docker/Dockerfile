FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    bzip2 \
    git \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

RUN wget -qO /tmp/miniconda.sh https://repo.anaconda.com/miniconda/Miniconda3-py310_24.7.1-0-Linux-x86_64.sh \
    && /bin/bash /tmp/miniconda.sh -b -p /opt/conda \
    && rm /tmp/miniconda.sh

ENV PATH=/opt/conda/bin:/usr/local/cuda/bin:$PATH
ENV CUDA_HOME=/usr/local/cuda

RUN conda create -n rtm_inpaint python=3.10.18 && conda clean -a -y

SHELL ["conda", "run", "-n", "rtm_inpaint", "/bin/bash", "-lc"]

# Python requirements (from exported environment)
COPY InpaintServer/docker/requirements_linux.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# PyTorch CUDA wheels (aligns with existing 1.12.1+cu113 usage).
RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cu113 \
    torch==1.12.1+cu113 \
    torchvision==0.13.1+cu113 \
    torchaudio==0.12.1+cu113

# Install mmcv with CUDA ops (provides mmcv._ext)
RUN pip uninstall -y mmcv || true && mim install mmcv==2.1.0

WORKDIR /app

COPY InpaintServer/RTMDet_Realtime/tcp_inpaint_server_subprocess.py /app/RTMDet_Realtime/
COPY InpaintServer/PC_Inpaint/rtmdet_inpainter_subprocess.py /app/PC_Inpaint/
COPY InpaintServer/PC_Inpaint/trt_subprocess_worker.py /app/PC_Inpaint/
COPY InpaintServer/docker/config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800_docker.py /app/PC_Inpaint/config/
COPY InpaintServer/docker/config/base/rtmdet-ins_s_8xb32-300e_coco.py /app/PC_Inpaint/config/base/
COPY InpaintServer/docker/config/base/rtmdet-ins_l_8xb32-300e_coco.py /app/PC_Inpaint/config/base/

ENV PYTHONPATH=/app/PC_Inpaint

EXPOSE 5566

CMD ["conda", "run", "-n", "rtm_inpaint", "python", "/app/RTMDet_Realtime/tcp_inpaint_server_subprocess.py", \
     "--engine", "/models/rtmdet-ins_s_arm_only_backbone.engine", \
     "--config", "/app/PC_Inpaint/config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800_docker.py", \
     "--weights", "/models/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth", \
     "--host", "0.0.0.0", "--port", "5566", \
     "--inference-width", "384", "--inference-height", "288", "--warmup"]
