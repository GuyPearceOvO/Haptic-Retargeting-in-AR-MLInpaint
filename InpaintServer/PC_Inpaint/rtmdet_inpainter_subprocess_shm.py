"""Hybrid TensorRT (subprocess with shared memory) + PyTorch head for RTMDet-Ins.

This module provides RTMDetInpainterSubprocessSHM, which uses process isolation
with shared memory for low-latency IPC:

- Subprocess: Runs pure TensorRT inference for backbone+neck (isolated pycuda)
- Main process: Runs PyTorch head decode + NMS + mask generation (isolated cuDNN)
- Communication: Shared memory (multiprocessing.shared_memory) instead of TCP

Usage:
    inpainter = RTMDetInpainterSubprocessSHM(
        engine_path="weights/rtmdet-ins_s_arm_only_backbone.engine",
        config_path="config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py",
        weights_path="weights/..../best_coco_segm_mAP_epoch_10.pth",
    )
    result = inpainter.inpaint(image_bgr)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from mmengine.structures import InstanceData
from mmdet.apis import init_detector
from multiprocessing import shared_memory, Value, Manager
import multiprocessing


class TensorRTSubprocessClientSHM:
    """Client that communicates with TensorRT subprocess worker via shared memory."""

    def __init__(
        self,
        engine_path: str,
        input_shape: Tuple[int, ...] = (1, 3, 288, 384),
        shm_name_prefix: Optional[str] = None,
    ):
        self.engine_path = engine_path
        self.input_shape = input_shape
        self.shm_name_prefix = shm_name_prefix or f"trt_worker_{uuid.uuid4().hex[:8]}"
        self.process: Optional[subprocess.Popen] = None
        self.output_info: List[Dict] = []
        self.input_dtype = np.float32
        self._lock = threading.Lock()

        # Shared memory objects
        self.shm_input: Optional[shared_memory.SharedMemory] = None
        self.shm_output: Optional[shared_memory.SharedMemory] = None
        self.flag_input_ready: Optional[Value] = None
        self.flag_output_ready: Optional[Value] = None
        self.flag_shutdown: Optional[Value] = None
        self.manager: Optional[Manager] = None

        # Calculate sizes
        self.input_size_bytes = int(np.prod(input_shape)) * np.dtype(self.input_dtype).itemsize
        self.output_size_bytes = 0  # Will be set after getting output info

        self._start_worker()

    def _start_worker(self):
        """Start the TensorRT worker subprocess."""
        worker_script = Path(__file__).parent / "trt_subprocess_worker_shm.py"

        cmd = [
            sys.executable,
            str(worker_script),
            "--engine", self.engine_path,
            "--shm-name-prefix", self.shm_name_prefix,
        ]

        print(f"[TRT-Client-SHM] Starting worker subprocess with prefix {self.shm_name_prefix}...")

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

        # Wait for worker to start
        time.sleep(1.0)

        # Create shared memory and synchronization objects
        self._create_shared_memory()

        # Wait a bit more for worker to be ready
        time.sleep(1.0)

        print(f"[TRT-Client-SHM] Worker started, PID: {self.process.pid}")

    def _create_shared_memory(self):
        """Create shared memory blocks and synchronization objects."""
        # We'll create output shared memory with a reasonable initial size
        # The actual size will be determined after first inference
        # For RTMDet, typical output size is around 1-10MB
        initial_output_size = 10 * 1024 * 1024  # 10MB initial

        try:
            # Create shared memory blocks
            self.shm_input = shared_memory.SharedMemory(
                name=f"{self.shm_name_prefix}_input",
                create=True,
                size=self.input_size_bytes
            )

            self.shm_output = shared_memory.SharedMemory(
                name=f"{self.shm_name_prefix}_output",
                create=True,
                size=initial_output_size
            )

            # Create synchronization flags using shared Value (Windows compatible)
            # Use shared memory for flags - create them in a separate shared memory block
            flag_shm_name = f"{self.shm_name_prefix}_flags"
            flag_shm_size = 3 * 4  # 3 int32 flags: input_ready, output_ready, shutdown
            try:
                self.flag_shm = shared_memory.SharedMemory(name=flag_shm_name, create=True, size=flag_shm_size)
            except FileExistsError:
                self.flag_shm = shared_memory.SharedMemory(name=flag_shm_name, create=False)

            # Initialize flags to 0
            flags = np.ndarray((3,), dtype=np.int32, buffer=self.flag_shm.buf)
            flags[:] = 0

            print(f"[TRT-Client-SHM] Created shared memory: input={self.input_size_bytes} bytes, output={initial_output_size} bytes, flags={flag_shm_size} bytes")

        except FileExistsError:
            # Shared memory already exists, try to connect
            self.shm_input = shared_memory.SharedMemory(name=f"{self.shm_name_prefix}_input", create=False)
            self.shm_output = shared_memory.SharedMemory(name=f"{self.shm_name_prefix}_output", create=False)
            self.flag_shm = shared_memory.SharedMemory(name=f"{self.shm_name_prefix}_flags", create=False)
            print(f"[TRT-Client-SHM] Connected to existing shared memory")

    def _get_output_info(self):
        """Get output tensor information from worker via a separate shared memory block."""
        # Create a small shared memory block for metadata
        shm_meta_name = f"{self.shm_name_prefix}_meta"
        meta_size = 64 * 1024  # 64KB should be enough for metadata

        # Wait for worker to create metadata shared memory
        max_wait = 10.0
        wait_interval = 0.1
        waited = 0.0
        shm_meta = None

        while waited < max_wait:
            try:
                shm_meta = shared_memory.SharedMemory(name=shm_meta_name, create=False)
                break
            except FileNotFoundError:
                time.sleep(wait_interval)
                waited += wait_interval
                if waited >= max_wait:
                    raise RuntimeError("Timeout waiting for worker metadata")

        # Read metadata (poll until it's written)
        waited = 0.0
        while waited < max_wait:
            try:
                meta_json = bytes(shm_meta.buf).split(b'\x00')[0]
                if len(meta_json) > 0:
                    meta = json.loads(meta_json.decode('utf-8'))
                    break
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass
            time.sleep(wait_interval)
            waited += wait_interval
            if waited >= max_wait:
                raise RuntimeError("Timeout waiting for worker metadata to be written")

        self.input_shape = tuple(meta["input_shape"])
        self.input_dtype = np.dtype(meta["input_dtype"])
        self.output_info = meta["outputs"]
        self.output_size_bytes = sum(info["size_bytes"] for info in self.output_info)

        # Cleanup metadata shared memory
        shm_meta.close()
        try:
            shm_meta.unlink()
        except:
            pass

        # Recreate output shared memory with correct size
        output_shm_name = f"{self.shm_name_prefix}_output"
        
        if self.shm_output:
            try:
                self.shm_output.close()
            except:
                pass
            try:
                self.shm_output.unlink()
            except:
                pass
            self.shm_output = None

        # Wait a bit for the old shared memory to be fully released (Windows needs more time)
        time.sleep(0.5)

        # Try to create new output shared memory with correct size
        max_retries = 5
        for retry in range(max_retries):
            try:
                self.shm_output = shared_memory.SharedMemory(
                    name=output_shm_name,
                    create=True,
                    size=self.output_size_bytes
                )
                break
            except FileExistsError:
                if retry < max_retries - 1:
                    # Try to force delete and retry
                    try:
                        existing = shared_memory.SharedMemory(name=output_shm_name, create=False)
                        existing.close()
                        existing.unlink()
                        time.sleep(0.2)
                    except:
                        pass
                else:
                    # Last retry: check if existing is large enough
                    try:
                        existing = shared_memory.SharedMemory(name=output_shm_name, create=False)
                        if existing.size >= self.output_size_bytes:
                            # Existing is large enough, reuse it
                            self.shm_output = existing
                            print(f"[TRT-Client-SHM] Reusing existing output shared memory (size={existing.size} bytes, need {self.output_size_bytes} bytes)")
                            break
                        else:
                            raise RuntimeError(f"Existing output shared memory too small: {existing.size} < {self.output_size_bytes}")
                    except Exception as e:
                        raise RuntimeError(f"Failed to create output shared memory after {max_retries} retries: {e}")

        print(f"[TRT-Client-SHM] Output info: {[o['name'] for o in self.output_info]}, total size={self.output_size_bytes} bytes")

    def infer(self, inp: np.ndarray) -> Dict[str, np.ndarray]:
        """Run inference via subprocess using shared memory."""
        with self._lock:
            # Initialize output info on first call
            if not self.output_info:
                self._get_output_info()

            # Prepare input
            inp = np.ascontiguousarray(inp.astype(self.input_dtype))
            if inp.shape != self.input_shape:
                raise ValueError(f"Input shape mismatch: expected {self.input_shape}, got {inp.shape}")

            # Measure write time
            t_write_start = time.perf_counter()
            # Write input to shared memory
            input_array = np.ndarray(self.input_shape, dtype=self.input_dtype, buffer=self.shm_input.buf)
            input_array[:] = inp[:]

            # Signal that input is ready (set flag to 1)
            flags = np.ndarray((3,), dtype=np.int32, buffer=self.flag_shm.buf)
            flags[0] = 1  # input_ready = 1
            t_write_end = time.perf_counter()
            write_time = (t_write_end - t_write_start) * 1000.0

            # Measure wait time
            t_wait_start = time.perf_counter()
            # Wait for output to be ready (poll flag[1])
            # Use busy-wait with occasional sleep for better performance
            timeout = 5.0
            start_time = time.perf_counter()
            poll_count = 0
            while flags[1] == 0:  # output_ready
                if time.perf_counter() - start_time > timeout:
                    raise RuntimeError("Timeout waiting for worker output")
                poll_count += 1
                # Busy-wait for first 100 iterations, then sleep briefly
                if poll_count < 100:
                    pass  # Busy-wait (check flag immediately)
                elif poll_count < 1000:
                    time.sleep(0.0001)  # 0.1ms for medium wait
                else:
                    time.sleep(0.001)  # 1ms for long wait
            t_wait_end = time.perf_counter()
            wait_time = (t_wait_end - t_wait_start) * 1000.0

            # Measure read time
            t_read_start = time.perf_counter()
            # Reset flags for next iteration
            flags[0] = 0  # input_ready = 0
            flags[1] = 0  # output_ready = 0

            # Read output from shared memory
            outputs = {}
            offset = 0
            for info in self.output_info:
                name = info["name"]
                shape = tuple(info["shape"])
                dtype = np.dtype(info["dtype"])
                size = info["size_bytes"]

                arr = np.ndarray(shape, dtype=dtype, buffer=self.shm_output.buf[offset:offset + size]).copy()
                outputs[name] = arr
                offset += size
            t_read_end = time.perf_counter()
            read_time = (t_read_end - t_read_start) * 1000.0

            # Store detailed timing
            self._last_write_time = write_time
            self._last_wait_time = wait_time
            self._last_read_time = read_time

            return outputs

    def shutdown(self):
        """Shutdown the worker subprocess."""
        if hasattr(self, 'flag_shm') and self.flag_shm:
            flags = np.ndarray((3,), dtype=np.int32, buffer=self.flag_shm.buf)
            flags[2] = 1  # shutdown = 1

        if self.process:
            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process = None

        # Cleanup shared memory
        if self.shm_input:
            try:
                self.shm_input.close()
                self.shm_input.unlink()
            except:
                pass
            self.shm_input = None

        if self.shm_output:
            try:
                self.shm_output.close()
                self.shm_output.unlink()
            except:
                pass
            self.shm_output = None

        if hasattr(self, 'flag_shm') and self.flag_shm:
            try:
                self.flag_shm.close()
                self.flag_shm.unlink()
            except:
                pass
            self.flag_shm = None

        print("[TRT-Client-SHM] Worker shutdown complete")

    def __del__(self):
        self.shutdown()


class RTMDetInpainterSubprocessSHM:
    """RTMDet inpainter using subprocess-isolated TensorRT + PyTorch head (shared memory)."""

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
        shm_name_prefix: Optional[str] = None,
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
        self._last_postprocess_time: float = 0.0
        self._last_write_time: float = 0.0
        self._last_wait_time: float = 0.0
        self._last_read_time: float = 0.0

        # Determine inference size
        if inference_size:
            self.inference_size = inference_size
        else:
            self.inference_size = (384, 288)  # (width, height)

        input_shape = (1, 3, self.inference_size[1], self.inference_size[0])

        # Start TensorRT subprocess with shared memory
        print(f"[Subprocess-SHM] Starting TensorRT subprocess with shared memory...")
        self.trt_client = TensorRTSubprocessClientSHM(
            engine_path=engine_path,
            input_shape=input_shape,
            shm_name_prefix=shm_name_prefix,
        )

        # Load PyTorch model for head only
        print(f"[Subprocess-SHM] Loading PyTorch model for head...")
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
        print("[Subprocess-SHM] Warmup done")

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

        # Run TensorRT backbone+neck in subprocess (shared memory)
        # Note: trt_client.infer() returns write/wait/read times, so we use those
        feats_np = self.trt_client.infer(inp)
        
        # Get detailed timing from trt_client
        write_time = getattr(self.trt_client, '_last_write_time', 0.0)
        wait_time = getattr(self.trt_client, '_last_wait_time', 0.0)
        read_time = getattr(self.trt_client, '_last_read_time', 0.0)
        
        # trt_time is the total communication time (write + wait + read)
        # The actual TensorRT inference happens in the worker, which is included in wait_time
        self._last_trt_time = write_time + wait_time + read_time
        self._last_write_time = write_time
        self._last_wait_time = wait_time
        self._last_read_time = read_time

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

        # 测量后处理时间
        t_postprocess_start = time.perf_counter()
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
        t_postprocess_end = time.perf_counter()
        self._last_postprocess_time = (t_postprocess_end - t_postprocess_start) * 1000.0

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
