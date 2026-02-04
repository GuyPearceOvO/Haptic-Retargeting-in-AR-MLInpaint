"""Hybrid TensorRT (subprocess) + PyTorch head for RTMDet-Ins.

This module provides RTMDetInpainterSubprocess, which uses process isolation
to avoid GPU memory conflicts between TensorRT and PyTorch:

- Subprocess: Runs pure TensorRT inference for backbone+neck (isolated pycuda)
- Main process: Runs PyTorch head decode + NMS + mask generation (isolated cuDNN)

Communication uses TCP socket for Windows compatibility.

Usage:
    inpainter = RTMDetInpainterSubprocess(
        engine_path="weights/rtmdet-ins_s_arm_only_backbone.engine",
        config_path="config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py",
        weights_path="weights/..../best_coco_segm_mAP_epoch_10.pth",
    )
    result = inpainter.inpaint(image_bgr)
"""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from mmengine.structures import InstanceData
from mmdet.apis import init_detector


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exactly 'size' bytes from socket."""
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(min(size - len(data), 65536))
        if not chunk:
            raise ConnectionError("Connection closed")
        data.extend(chunk)
    return bytes(data)


class TensorRTSubprocessClient:
    """Client that communicates with TensorRT subprocess worker via TCP."""

    def __init__(
        self,
        engine_path: str,
        input_shape: Tuple[int, ...] = (1, 3, 288, 384),
        worker_port: int = 15566,
    ):
        self.engine_path = engine_path
        self.input_shape = input_shape
        self.worker_port = worker_port
        self.process: Optional[subprocess.Popen] = None
        self.socket: Optional[socket.socket] = None
        self.output_info: List[Dict] = []
        self.input_dtype = np.float32
        self._lock = threading.Lock()

        self._start_worker()

    def _start_worker(self):
        """Start the TensorRT worker subprocess."""
        worker_script = Path(__file__).parent / "trt_subprocess_worker.py"

        cmd = [
            sys.executable,
            str(worker_script),
            "--engine", self.engine_path,
            "--port", str(self.worker_port),
        ]

        print(f"[TRT-Client] Starting worker subprocess on port {self.worker_port}...")

        # Start subprocess with CREATE_NEW_PROCESS_GROUP on Windows
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP

        self.process = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

        # Start a thread to read subprocess output
        def read_output():
            if self.process and self.process.stdout:
                for line in iter(self.process.stdout.readline, b""):
                    print(line.decode("utf-8", errors="replace").rstrip())

        output_thread = threading.Thread(target=read_output, daemon=True)
        output_thread.start()

        # Wait for worker to start and connect
        time.sleep(2.0)  # Give worker time to start

        # Connect to worker
        max_retries = 10
        for i in range(max_retries):
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.connect(("127.0.0.1", self.worker_port))
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                break
            except ConnectionRefusedError:
                if i < max_retries - 1:
                    time.sleep(0.5)
                else:
                    raise RuntimeError(f"Failed to connect to worker after {max_retries} retries")

        # Receive output info
        self._read_output_info()
        print(f"[TRT-Client] Connected to worker, PID: {self.process.pid}")

    def _read_output_info(self):
        """Read output tensor information from worker."""
        # Read info length
        len_data = recv_exact(self.socket, 4)
        info_len = struct.unpack("!I", len_data)[0]

        # Read info data
        info_data = recv_exact(self.socket, info_len)
        info = json.loads(info_data.decode("utf-8"))

        self.input_shape = tuple(info["input_shape"])
        self.input_dtype = np.dtype(info["input_dtype"])
        self.output_info = info["outputs"]

        print(f"[TRT-Client] Input shape: {self.input_shape}, dtype: {self.input_dtype}")
        print(f"[TRT-Client] Outputs: {[o['name'] for o in self.output_info]}")

    def infer(self, inp: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference via subprocess."""
        with self._lock:
            # Serialize input
            inp = np.ascontiguousarray(inp.astype(self.input_dtype))
            input_data = inp.tobytes()

            # Send input length and data
            self.socket.sendall(struct.pack("!I", len(input_data)))
            self.socket.sendall(input_data)

            # Read output length
            len_data = recv_exact(self.socket, 4)
            output_len = struct.unpack("!I", len_data)[0]

            # Read output data
            output_data = recv_exact(self.socket, output_len)

            # Deserialize outputs
            outputs = {}
            offset = 0
            for info in self.output_info:
                name = info["name"]
                shape = tuple(info["shape"])
                dtype = np.dtype(info["dtype"])
                size = info["size_bytes"]

                arr = np.frombuffer(
                    output_data[offset:offset + size],
                    dtype=dtype
                ).reshape(shape).copy()
                outputs[name] = arr
                offset += size

            return outputs

    def shutdown(self):
        """Shutdown the worker subprocess."""
        if self.socket:
            try:
                # Send shutdown signal (length = 0)
                self.socket.sendall(struct.pack("!I", 0))
            except:
                pass
            try:
                self.socket.close()
            except:
                pass
            self.socket = None

        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

        print("[TRT-Client] Worker shutdown complete")

    def __del__(self):
        self.shutdown()


class RTMDetInpainterSubprocess:
    """RTMDet inpainter using subprocess-isolated TensorRT + PyTorch head."""

    def __init__(
        self,
        *,
        engine_path: str,
        config_path: str,
        weights_path: str,
        score_threshold: float = 0.3,
        inference_size: Optional[Tuple[int, int]] = None,
        inpaint_radius: int = 3,
        inpaint_flags: int = cv2.INPAINT_TELEA,
        warmup: bool = False,
        mask_dilate: int = 2,
        mask_close: int = 3,
        min_area: int = 64,
        keep_frames: int = 2,
        roi_margin: int = 20,
        worker_port: int = 15566,
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.inpaint_radius = int(inpaint_radius)
        self.inpaint_flags = int(inpaint_flags)
        self.mask_dilate = int(mask_dilate)
        self.mask_close = int(mask_close)
        self.min_area = int(min_area)
        self.keep_frames = int(keep_frames)
        self.roi_margin = max(0, int(roi_margin))
        self._prev_mask: Optional[np.ndarray] = None
        self._prev_ttl = 0
        self.last_debug: Optional[dict] = None
        self._lock = threading.Lock()
        self._last_infer_time: float = 0.0
        self._last_inpaint_time: float = 0.0
        self._last_trt_time: float = 0.0
        self._last_head_time: float = 0.0
        self._last_nms_time: float = 0.0

        # Determine inference size
        if inference_size:
            self.inference_size = inference_size
        else:
            self.inference_size = (384, 288)  # (width, height)

        input_shape = (1, 3, self.inference_size[1], self.inference_size[0])

        # Start TensorRT subprocess
        print(f"[Subprocess-Hybrid] Starting TensorRT subprocess...")
        self.trt_client = TensorRTSubprocessClient(
            engine_path=engine_path,
            input_shape=input_shape,
            worker_port=worker_port,
        )

        # Load PyTorch model for head only
        print(f"[Subprocess-Hybrid] Loading PyTorch model for head...")
        model = init_detector(config_path, weights_path, device="cuda:0")
        model.eval()
        self.head = model.bbox_head
        self.model = model

        self.strides = [8, 16, 32]

        if warmup:
            self.warmup()

    def warmup(self):
        """Run warmup inference."""
        w, h = self.inference_size
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        _ = self._run_inference(dummy)
        print("[Subprocess-Hybrid] Warmup done")

    def _preprocess(self, bgr: np.ndarray) -> np.ndarray:
        """Preprocess image for TensorRT backbone."""
        img = bgr.astype(np.float32)
        mean = np.array([103.53, 116.28, 123.675], dtype=np.float32)
        std = np.array([57.375, 57.12, 58.395], dtype=np.float32)
        img = (img - mean) / std
        img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]
        return img

    def _run_inference(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run full inference pipeline."""
        h, w = image_bgr.shape[:2]
        infer_w, infer_h = self.inference_size

        if (w, h) != (infer_w, infer_h):
            inp_img = cv2.resize(image_bgr, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)
        else:
            inp_img = image_bgr

        inp = self._preprocess(inp_img)

        # Run TensorRT backbone+neck in subprocess (包含 TCP 通信)
        t_trt_start = time.perf_counter()
        with self._lock:
            feats_np = self.trt_client.infer(inp)
        t_trt_end = time.perf_counter()
        self._last_trt_time = (t_trt_end - t_trt_start) * 1000.0

        # Convert features to PyTorch tensors
        feats = [torch.from_numpy(feats_np[k]).cuda() for k in sorted(feats_np.keys())]

        # Run PyTorch head
        t_head_start = time.perf_counter()
        with torch.no_grad():
            cls_scores, bbox_preds, kernel_preds, mask_feats = self.head(feats)
        t_head_end = time.perf_counter()
        self._last_head_time = (t_head_end - t_head_start) * 1000.0

        img_meta = dict(
            img_shape=(infer_h, infer_w, 3),
            pad_shape=(infer_h, infer_w, 3),
            scale_factor=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            flip=False,
        )
        batch_img_metas = [img_meta]

        # NMS + mask 生成
        t_nms_start = time.perf_counter()
        with torch.no_grad():
            results_list = self.head.predict_by_feat(
                cls_scores,
                bbox_preds,
                kernel_preds,
                mask_feats,
                None,
                batch_img_metas,
                cfg=self.model.test_cfg,
                rescale=False,
                with_nms=True,
            )

        det_mask = np.zeros((infer_h, infer_w), dtype=bool)
        if results_list and isinstance(results_list[0], InstanceData):
            inst: InstanceData = results_list[0]
            if inst.get("masks", None) is not None and inst.scores.numel() > 0:
                keep = inst.scores >= self.score_threshold
                if keep.any():
                    masks = inst.masks[keep].to(torch.bool).cpu().numpy()
                    det_mask = np.any(masks, axis=0)

        if (infer_h, infer_w) != (h, w):
            det_mask = cv2.resize(
                det_mask.astype(np.uint8), (w, h),
                interpolation=cv2.INTER_NEAREST
            ).astype(bool)

        t_nms_end = time.perf_counter()
        self._last_nms_time = (t_nms_end - t_nms_start) * 1000.0

        return det_mask

    def inpaint(self, image_bgr: np.ndarray, prior_mask: Optional[np.ndarray] = None) -> np.ndarray:
        """Execute segmentation + inpainting on a BGR input image."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("image_bgr must be HxWx3 BGR")

        h, w = image_bgr.shape[:2]
        
        # 测量推理时间
        t_infer_start = time.perf_counter()
        mask = self._run_inference(image_bgr)
        t_infer_end = time.perf_counter()
        self._last_infer_time = (t_infer_end - t_infer_start) * 1000.0

        # Temporal persistence
        if not mask.any() and self._prev_mask is not None and self._prev_ttl > 0:
            mask = self._prev_mask.copy()
            self._prev_ttl -= 1
        elif mask.any():
            self._prev_mask = mask.copy()
            self._prev_ttl = max(0, self.keep_frames)

        if self.min_area > 1:
            mask = self._filter_small(mask, self.min_area)

        k = max(self.mask_close, self.mask_dilate)
        if k > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2 + 1, k * 2 + 1))
            mu8 = (mask.astype(np.uint8)) * 255
            if self.mask_close > 0:
                mu8 = cv2.morphologyEx(mu8, cv2.MORPH_CLOSE, kernel, iterations=1)
            if self.mask_dilate > 0:
                mu8 = cv2.dilate(mu8, kernel, iterations=1)
            mask = mu8 > 0

        inpaint_mask = (mask.astype(np.uint8)) * 255

        # 测量 Inpainting 时间
        t_inpaint_start = time.perf_counter()
        if not mask.any():
            repaired = image_bgr.copy()
            bbox = np.array([0, 0, 0, 0], dtype=np.int32)
        else:
            ys, xs = np.nonzero(mask)
            margin = self.roi_margin
            y0 = max(int(ys.min()) - margin, 0)
            y1 = min(int(ys.max()) + margin, h - 1)
            x0 = max(int(xs.min()) - margin, 0)
            x1 = min(int(xs.max()) + margin, w - 1)

            if y1 <= y0 or x1 <= x0:
                repaired = cv2.inpaint(image_bgr, inpaint_mask, self.inpaint_radius, self.inpaint_flags)
                bbox = np.array([0, h - 1, 0, w - 1], dtype=np.int32)
            else:
                output = image_bgr.copy()
                roi_img = output[y0:y1 + 1, x0:x1 + 1]
                roi_mask = inpaint_mask[y0:y1 + 1, x0:x1 + 1]
                roi_result = cv2.inpaint(roi_img, roi_mask, self.inpaint_radius, self.inpaint_flags)
                output[y0:y1 + 1, x0:x1 + 1] = roi_result
                repaired = output
                bbox = np.array([y0, y1, x0, x1], dtype=np.int32)
        t_inpaint_end = time.perf_counter()
        self._last_inpaint_time = (t_inpaint_end - t_inpaint_start) * 1000.0

        self.last_debug = dict(det_mask=mask.astype(np.uint8), inpaint_mask=inpaint_mask, bbox=bbox)
        return repaired

    @staticmethod
    def _filter_small(mask: np.ndarray, min_area: int) -> np.ndarray:
        """Remove small connected components."""
        mu8 = mask.astype(np.uint8)
        num, labels, stats, _ = cv2.connectedComponentsWithStats((mu8 > 0).astype(np.uint8), connectivity=8)
        if num <= 1:
            return mu8 > 0
        keep = np.zeros_like(mu8, dtype=bool)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                keep |= labels == i
        return keep

    def shutdown(self):
        """Shutdown the TensorRT subprocess."""
        if hasattr(self, 'trt_client'):
            self.trt_client.shutdown()

    def __del__(self):
        self.shutdown()


# Test function
def test_subprocess_inpainter():
    """Test the subprocess-based inpainter."""
    import time

    engine_path = "weights/rtmdet-ins_s_arm_only_backbone.engine"
    config_path = "config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py"
    weights_path = "weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth"

    print("Creating inpainter...")
    inpainter = RTMDetInpainterSubprocess(
        engine_path=engine_path,
        config_path=config_path,
        weights_path=weights_path,
        inference_size=(384, 288),
        warmup=True,
    )

    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    print("Running warmup...")
    for _ in range(5):
        _ = inpainter.inpaint(test_img)

    print("Running benchmark...")
    times = []
    for i in range(50):
        start = time.perf_counter()
        _ = inpainter.inpaint(test_img)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        if (i + 1) % 10 == 0:
            print(f"  Frame {i + 1}: {elapsed:.2f} ms")

    times = np.array(times)
    print(f"\nResults:")
    print(f"  Mean: {np.mean(times):.2f} ms")
    print(f"  Std: {np.std(times):.2f} ms")
    print(f"  Min: {np.min(times):.2f} ms")
    print(f"  Max: {np.max(times):.2f} ms")
    print(f"  FPS: {1000 / np.mean(times):.1f}")

    inpainter.shutdown()


if __name__ == "__main__":
    test_subprocess_inpainter()
