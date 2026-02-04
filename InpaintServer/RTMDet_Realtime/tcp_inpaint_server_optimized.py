"""Optimized TCP server using ONNX Runtime or TensorRT for inference.

This server provides significantly faster inference compared to the original
mmdetection-based server by using either ONNX Runtime or TensorRT.

Usage (ONNX):
    python tcp_inpaint_server_optimized.py \
        --backend onnx \
        --model weights/rtmdet-ins_s_arm_only.onnx \
        --host 127.0.0.1 --port 5566

Usage (TensorRT Hybrid: TRT backbone/neck + PyTorch head):
    python tcp_inpaint_server_optimized.py \
        --backend tensorrt \
        --model ../PC_Inpaint/weights/rtmdet-ins_s_arm_only_backbone.engine \
        --config ../PC_Inpaint/config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py \
        --weights ../PC_Inpaint/weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth \
        --host 127.0.0.1 --port 5566

Performance comparison (RTX 3060):
    - Original (mmdet):     ~7 FPS  (137ms inference)
    - ONNX Runtime:         ~15-25 FPS (40-65ms inference)
    - TensorRT FP16:        ~30-50 FPS (20-35ms inference)
"""
from __future__ import annotations

import argparse
import csv
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple, List, Union

import cv2
import numpy as np

SERVER_ROOT = Path(__file__).resolve().parents[1]
PC_INPAINT = SERVER_ROOT / "PC_Inpaint"
import sys
if str(PC_INPAINT) not in sys.path:
    sys.path.insert(0, str(PC_INPAINT))


def create_inpainter(args: argparse.Namespace):
    """Create inpainter based on backend type.
    
    Args:
        args: Command line arguments
        
    Returns:
        Inpainter instance (ONNX or TensorRT based)
    """
    inference_size: Optional[Tuple[int, int]] = None
    if args.inference_width and args.inference_height:
        inference_size = (args.inference_width, args.inference_height)
    
    common_kwargs = {
        'score_threshold': args.score_threshold,
        'inference_size': inference_size,
        'inpaint_radius': args.inpaint_radius,
        'inpaint_flags': cv2.INPAINT_TELEA,
        'warmup': args.warmup,
        'mask_dilate': args.mask_dilate,
        'mask_close': args.mask_close,
        'min_area': args.min_area,
        'keep_frames': args.keep_frames,
        'roi_margin': args.roi_margin,
    }
    
    if args.backend == 'onnx':
        from rtmdet_inpainter_onnx import RTMDetInpainterONNX
        print(f"[info] Using ONNX Runtime backend")
        return RTMDetInpainterONNX(
            onnx_path=args.model,
            device=args.device,
            **common_kwargs,
        )
    elif args.backend == 'tensorrt':
        # Hybrid: TensorRT backbone/neck + PyTorch head (decode+NMS+mask)
        from rtmdet_inpainter_tensorrt_hybrid import RTMDetInpainterTensorRTHybrid
        print(f"[info] Using TensorRT hybrid backend (TRT feat + PyTorch head)")
        return RTMDetInpainterTensorRTHybrid(
            engine_path=args.model,
            config_path=args.config,
            weights_path=args.weights,
            **common_kwargs,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")


def overlay_mask(image_bgr: np.ndarray, mask_u8: np.ndarray, color=(0, 0, 255), alpha: float = 0.4) -> np.ndarray:
    """Overlay mask on image for visualization."""
    if image_bgr is None or mask_u8 is None:
        return image_bgr
    img = image_bgr if image_bgr.ndim == 3 and image_bgr.shape[2] == 3 else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    mask_bool = mask_u8.astype(bool)
    if not mask_bool.any():
        return img
    overlay = img.copy()
    color_arr = np.zeros_like(img)
    color_arr[:, :] = color
    overlay[mask_bool] = cv2.addWeighted(img[mask_bool], 1.0 - alpha, color_arr[mask_bool], alpha, 0)
    return overlay


def save_debug_frame(out_dir: Path, index: int, orig_bgr: np.ndarray, processed_bgr: np.ndarray, debug_info: dict) -> None:
    """Save debug frames for inspection."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{index:06d}"
        cv2.imwrite(str(out_dir / f"{stem}_orig.jpg"), orig_bgr)
        cv2.imwrite(str(out_dir / f"{stem}_inpaint.jpg"), processed_bgr)

        det_mask = debug_info.get("det_mask")
        final_mask = debug_info.get("final_mask")

        if det_mask is not None:
            det_u8 = (det_mask.astype(np.uint8) * 255) if det_mask.max() <= 1 else det_mask.astype(np.uint8)
            cv2.imwrite(str(out_dir / f"{stem}_det.png"), det_u8)
            cv2.imwrite(str(out_dir / f"{stem}_det_overlay.jpg"), overlay_mask(orig_bgr, det_u8, color=(0, 0, 255)))

        if final_mask is not None:
            union_u8 = (final_mask.astype(np.uint8) * 255) if final_mask.max() <= 1 else final_mask.astype(np.uint8)
            cv2.imwrite(str(out_dir / f"{stem}_union.png"), union_u8)
            cv2.imwrite(str(out_dir / f"{stem}_union_overlay.jpg"), overlay_mask(orig_bgr, union_u8, color=(255, 0, 0)))
    except Exception as exc:
        print(f"[debug] failed to save frame {index}: {exc}")


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exact number of bytes from socket."""
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("remote closed the connection")
        data.extend(chunk)
    return bytes(data)


def decode_image(data: bytes) -> Optional[np.ndarray]:
    """Decode JPEG bytes to numpy array."""
    if not data:
        return None
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_image(image: np.ndarray, quality: int) -> Optional[bytes]:
    """Encode numpy array to JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return buf.tobytes()


def send_frame(conn: socket.socket, payload: bytes) -> None:
    """Send frame with length header."""
    conn.sendall(struct.pack("!I", len(payload)))
    conn.sendall(payload)


class PerformanceRecorder:
    """Thread-safe performance data recorder for CSV export."""
    
    def __init__(self, csv_path: Optional[Path] = None):
        self.csv_path = csv_path
        self.records: List[dict] = []
        self.lock = threading.Lock()
        self.start_time = time.perf_counter()
        self.global_frame_index = 0
    
    def reset(self) -> None:
        """Reset recorder for a new session."""
        with self.lock:
            self.records.clear()
            self.start_time = time.perf_counter()
            self.global_frame_index = 0
            print("[perf] Recorder reset for new session")
    
    def record(self, decode_ms: float, infer_ms: float, encode_ms: float, total_ms: float) -> None:
        """Record a frame's timing data."""
        if self.csv_path is None:
            return
        with self.lock:
            self.records.append({
                "FrameIndex": self.global_frame_index,
                "Timestamp": time.perf_counter() - self.start_time,
                "Decode_ms": decode_ms,
                "Infer_ms": infer_ms,
                "Encode_ms": encode_ms,
                "Total_ms": total_ms,
            })
            self.global_frame_index += 1
    
    def save(self) -> None:
        """Save all recorded data to CSV file."""
        if self.csv_path is None or not self.records:
            return
        try:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock:
                with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=["FrameIndex", "Timestamp", "Decode_ms", "Infer_ms", "Encode_ms", "Total_ms"])
                    writer.writeheader()
                    writer.writerows(self.records)
                record_count = len(self.records)
            
            print(f"[perf] Saved {record_count} records to {self.csv_path}")
            
            with self.lock:
                if self.records:
                    decode_avg = sum(r["Decode_ms"] for r in self.records) / len(self.records)
                    infer_avg = sum(r["Infer_ms"] for r in self.records) / len(self.records)
                    encode_avg = sum(r["Encode_ms"] for r in self.records) / len(self.records)
                    total_avg = sum(r["Total_ms"] for r in self.records) / len(self.records)
                    fps_avg = 1000.0 / total_avg if total_avg > 0 else 0
                    print(f"[perf] Average: Decode={decode_avg:.2f}ms, Infer={infer_avg:.2f}ms, Encode={encode_avg:.2f}ms, Total={total_avg:.2f}ms, FPS={fps_avg:.1f}")
        except Exception as exc:
            print(f"[perf] Failed to save CSV: {exc}")


def handle_client(
    conn: socket.socket,
    addr: Tuple[str, int],
    *,
    inpainter,  # Union type of ONNX or TensorRT inpainter
    infer_lock: threading.Lock,
    jpeg_quality: int,
    debug_dir: Optional[Path] = None,
    debug_every: int = 0,
    perf_recorder: Optional[PerformanceRecorder] = None,
) -> None:
    """Handle a single client connection."""
    print(f"[+] connected from {addr}")
    frame_index = 0
    
    if perf_recorder is not None:
        perf_recorder.reset()
    
    try:
        while True:
            header = recv_exact(conn, 8)
            img_length, mask_length = struct.unpack("!II", header)
            if img_length <= 0:
                print(f"[warn] invalid frame length {img_length}, closing {addr}")
                break

            payload = recv_exact(conn, img_length)
            # Discard any mask payload (server handles detection)
            if mask_length > 0:
                _ = recv_exact(conn, mask_length)

            recv_time = time.perf_counter()
            
            # === Decode timing ===
            t_decode_start = time.perf_counter()
            image = decode_image(payload)
            decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
            
            if image is None:
                print(f"[warn] decode failed, echoing raw payload to {addr}")
                send_frame(conn, payload)
                continue

            # === Inference timing ===
            try:
                t_infer_start = time.perf_counter()
                with infer_lock:
                    processed = inpainter.inpaint(image, prior_mask=None)
                infer_ms = (time.perf_counter() - t_infer_start) * 1000.0
                debug_info = getattr(inpainter, "last_debug", None)
            except Exception as exc:
                print(f"[error] inference failed: {exc}")
                import traceback
                traceback.print_exc()
                processed = image
                infer_ms = -1.0
                debug_info = None

            if (
                debug_dir is not None
                and debug_every > 0
                and frame_index % debug_every == 0
                and debug_info
            ):
                save_debug_frame(debug_dir, frame_index, image, processed, debug_info)

            # === Encode timing ===
            t_encode_start = time.perf_counter()
            encoded = encode_image(processed, jpeg_quality)
            encode_ms = (time.perf_counter() - t_encode_start) * 1000.0
            
            if encoded is None:
                print(f"[warn] encode failed, echoing raw payload to {addr}")
                send_frame(conn, payload)
                continue

            send_frame(conn, encoded)
            total_ms = (time.perf_counter() - recv_time) * 1000.0
            fps = 1000.0 / total_ms if total_ms > 0 else 0.0
            
            if perf_recorder is not None:
                perf_recorder.record(decode_ms, infer_ms, encode_ms, total_ms)
            
            print(
                f"[frame] size={img_length:6d} bytes | decode={decode_ms:5.1f} ms | infer={infer_ms:6.1f} ms | encode={encode_ms:5.1f} ms | total={total_ms:6.1f} ms | fps={fps:5.1f}",
            )
            frame_index += 1
    except ConnectionError as exc:
        print(f"[-] {addr} disconnected: {exc}")
    finally:
        conn.close()
        if perf_recorder is not None:
            perf_recorder.save()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optimized TCP inpainting server (ONNX/TensorRT)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # ONNX Runtime (GPU)
  python tcp_inpaint_server_optimized.py --backend onnx --model ../PC_Inpaint/weights/rtmdet.onnx

  # TensorRT Hybrid (TRT backbone/neck + PyTorch head)
  python tcp_inpaint_server_optimized.py --backend tensorrt \\
    --model ../PC_Inpaint/weights/rtmdet-ins_s_arm_only_backbone.engine \\
    --config ../PC_Inpaint/config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py \\
    --weights ../PC_Inpaint/weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth
        """
    )
    
    # Backend selection
    parser.add_argument("--backend", choices=["onnx", "tensorrt"], required=True,
                        help="Inference backend: onnx or tensorrt")
    parser.add_argument("--model", required=True,
                        help="Path to ONNX model (.onnx) or TensorRT engine (.engine)")
    parser.add_argument("--config", default=str(PC_INPAINT / "config" / "rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py"),
                        help="(TensorRT hybrid) mmdet config path for head decode/NMS")
    parser.add_argument("--weights", default=str(PC_INPAINT / "weights" / "rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800" / "best_coco_segm_mAP_epoch_10.pth"),
                        help="(TensorRT hybrid) checkpoint path for head decode/NMS")
    parser.add_argument("--device", default="cuda",
                        help="Device for ONNX inference (cuda or cpu)")
    
    # Server settings
    parser.add_argument("--host", default="127.0.0.1", help="Address to bind")
    parser.add_argument("--port", type=int, default=5566, help="Port to bind")
    
    # Inference settings
    parser.add_argument("--score-threshold", type=float, default=0.3,
                        help="Ignore detections below this score")
    parser.add_argument("--inference-width", type=int, default=384,
                        help="Resize width before inference")
    parser.add_argument("--inference-height", type=int, default=288,
                        help="Resize height before inference")
    parser.add_argument("--warmup", action="store_true",
                        help="Run warmup inference during startup")
    
    # Post-processing
    parser.add_argument("--inpaint-radius", type=int, default=3,
                        help="OpenCV inpaint radius")
    parser.add_argument("--mask-dilate", type=int, default=2,
                        help="Dilate mask by k pixels")
    parser.add_argument("--mask-close", type=int, default=3,
                        help="Close small holes")
    parser.add_argument("--min-area", type=int, default=64,
                        help="Filter blobs smaller than this")
    parser.add_argument("--keep-frames", type=int, default=2,
                        help="Temporal persistence frames")
    parser.add_argument("--roi-margin", type=int, default=20,
                        help="Margin around detected bbox")
    
    # Output settings
    parser.add_argument("--jpeg-quality", type=int, default=80,
                        help="JPEG quality for response")
    parser.add_argument("--debug-dir", type=str, default="",
                        help="Directory to dump debug frames")
    parser.add_argument("--debug-every", type=int, default=0,
                        help="Dump one frame every N frames")
    parser.add_argument("--perf-csv", type=str, default="",
                        help="CSV file for per-frame timing")
    
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    
    print("=" * 60)
    print("Optimized TCP Inpainting Server")
    print("=" * 60)
    print(f"Backend:     {args.backend.upper()}")
    print(f"Model:       {args.model}")
    print(f"Device:      {args.device}")
    print(f"Address:     {args.host}:{args.port}")
    print(f"Input size:  {args.inference_width}x{args.inference_height}")
    print("=" * 60)
    
    # Create inpainter
    inpainter = create_inpainter(args)
    infer_lock = threading.Lock()
    
    # Create performance recorder
    perf_recorder = None
    if args.perf_csv:
        perf_csv_path = Path(args.perf_csv)
        perf_recorder = PerformanceRecorder(perf_csv_path)
        print(f"[perf] Will save timing data to: {perf_csv_path}")

    # Start server
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen()
        print(f"[*] Listening on {args.host}:{args.port}")
        print(f"[*] Ready for connections...")
        
        while True:
            conn, addr = server.accept()
            thread = threading.Thread(
                target=handle_client,
                args=(conn, addr),
                kwargs={
                    "inpainter": inpainter,
                    "infer_lock": infer_lock,
                    "jpeg_quality": args.jpeg_quality,
                    "debug_dir": Path(args.debug_dir) if args.debug_dir else None,
                    "debug_every": max(0, args.debug_every),
                    "perf_recorder": perf_recorder,
                },
                daemon=True,
            )
            thread.start()


if __name__ == "__main__":
    main()

