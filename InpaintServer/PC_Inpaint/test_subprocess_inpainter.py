"""Test script for subprocess-based TensorRT inference.

Run this script to verify the subprocess approach works correctly
before using it with the TCP server.

Usage:
    cd InpaintServer/PC_Inpaint
    python test_subprocess_inpainter.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).resolve().parent

# Change to the script directory so relative paths work
os.chdir(SCRIPT_DIR)

# Add to path
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


def test_trt_subprocess_client():
    """Test the TensorRT subprocess client in isolation."""
    print("=" * 60)
    print("Test 1: TensorRT Subprocess Client")
    print("=" * 60)

    engine_path = "weights/rtmdet-ins_s_arm_only_backbone.engine"
    if not Path(engine_path).exists():
        print(f"[skip] Engine not found: {engine_path}")
        print("[info] Please run convert_to_tensorrt.py first to generate the engine")
        return False

    # Test loading engine directly (this should work)
    print("[test] Loading TensorRT engine directly...")
    try:
        from trt_subprocess_worker import load_tensorrt_engine
        engine, context, cuda, trt = load_tensorrt_engine(engine_path)
        print("[pass] TensorRT engine loaded successfully")
        del engine, context
        return True
    except Exception as e:
        print(f"[fail] Failed to load engine: {e}")
        return False


def test_subprocess_communication():
    """Test subprocess client-worker communication via TCP."""
    print("\n" + "=" * 60)
    print("Test 2: Subprocess Communication (TCP)")
    print("=" * 60)

    from rtmdet_inpainter_subprocess import TensorRTSubprocessClient

    engine_path = "weights/rtmdet-ins_s_arm_only_backbone.engine"
    if not Path(engine_path).exists():
        print(f"[skip] Engine not found: {engine_path}")
        return False

    input_shape = (1, 3, 288, 384)

    print("[test] Starting TensorRT subprocess (TCP)...")
    try:
        client = TensorRTSubprocessClient(
            engine_path=engine_path,
            input_shape=input_shape,
            worker_port=15566,
        )
        print("[pass] Subprocess started successfully")

        # Test inference
        print("[test] Running inference...")
        dummy_input = np.random.randn(*input_shape).astype(np.float32)
        outputs = client.infer(dummy_input)

        print(f"[pass] Inference completed, outputs: {list(outputs.keys())}")
        for name, arr in outputs.items():
            print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")

        # Benchmark
        print("[test] Running benchmark (20 iterations)...")
        times = []
        for _ in range(20):
            start = time.perf_counter()
            _ = client.infer(dummy_input)
            times.append((time.perf_counter() - start) * 1000)

        times = np.array(times)
        print(f"[info] Mean: {np.mean(times):.2f} ms, Std: {np.std(times):.2f} ms")
        print(f"[info] TensorRT backbone FPS: {1000 / np.mean(times):.1f}")

        client.shutdown()
        print("[pass] Subprocess shutdown successfully")
        return True

    except Exception as e:
        print(f"[fail] Subprocess test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_full_inpainter():
    """Test the full subprocess-based inpainter."""
    print("\n" + "=" * 60)
    print("Test 3: Full Subprocess Inpainter")
    print("=" * 60)

    engine_path = "weights/rtmdet-ins_s_arm_only_backbone.engine"
    config_path = "config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py"
    weights_path = "weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth"

    if not Path(engine_path).exists():
        print(f"[skip] Engine not found: {engine_path}")
        return False
    if not Path(config_path).exists():
        print(f"[skip] Config not found: {config_path}")
        return False
    if not Path(weights_path).exists():
        print(f"[skip] Weights not found: {weights_path}")
        return False

    from rtmdet_inpainter_subprocess import RTMDetInpainterSubprocess

    print("[test] Creating subprocess inpainter...")
    try:
        inpainter = RTMDetInpainterSubprocess(
            engine_path=engine_path,
            config_path=config_path,
            weights_path=weights_path,
            inference_size=(384, 288),
            warmup=True,
        )
        print("[pass] Inpainter created successfully")

        # Test with dummy image
        print("[test] Running inpainting on test image...")
        test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Warmup
        for _ in range(3):
            _ = inpainter.inpaint(test_img)

        # Benchmark
        print("[test] Running benchmark (30 iterations)...")
        times = []
        for i in range(30):
            start = time.perf_counter()
            _ = inpainter.inpaint(test_img)
            elapsed = (time.perf_counter() - start) * 1000
            times.append(elapsed)
            if (i + 1) % 10 == 0:
                print(f"  Frame {i + 1}: {elapsed:.2f} ms")

        times = np.array(times)
        print(f"\n[Results]")
        print(f"  Mean: {np.mean(times):.2f} ms")
        print(f"  Std: {np.std(times):.2f} ms")
        print(f"  Min: {np.min(times):.2f} ms")
        print(f"  Max: {np.max(times):.2f} ms")
        print(f"  FPS: {1000 / np.mean(times):.1f}")

        inpainter.shutdown()
        print("[pass] Full inpainter test completed")
        return True

    except Exception as e:
        print(f"[fail] Full inpainter test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_comparison_with_original():
    """Compare performance with original PyTorch implementation."""
    print("\n" + "=" * 60)
    print("Test 4: Performance Comparison")
    print("=" * 60)

    engine_path = "weights/rtmdet-ins_s_arm_only_backbone.engine"
    config_path = "config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py"
    weights_path = "weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth"

    if not Path(engine_path).exists():
        print(f"[skip] Engine not found, skipping comparison")
        return True

    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    num_iters = 20

    # Test original PyTorch implementation
    print("[test] Testing original PyTorch implementation...")
    try:
        from rtmdet_inpainter_stable import RTMDetInpainterStable

        original = RTMDetInpainterStable(
            config_path=config_path,
            weights_path=weights_path,
            device="cuda:0",
            inference_size=(384, 288),
            warmup=True,
        )

        # Warmup
        for _ in range(3):
            _ = original.inpaint(test_img)

        # Benchmark
        original_times = []
        for _ in range(num_iters):
            start = time.perf_counter()
            _ = original.inpaint(test_img)
            original_times.append((time.perf_counter() - start) * 1000)

        original_mean = np.mean(original_times)
        original_fps = 1000 / original_mean
        print(f"  Original PyTorch: {original_mean:.2f} ms ({original_fps:.1f} FPS)")
        del original

    except Exception as e:
        print(f"  [warn] Original test failed: {e}")
        original_mean = None
        original_fps = None

    # Test subprocess implementation
    print("[test] Testing subprocess TensorRT implementation...")
    try:
        from rtmdet_inpainter_subprocess import RTMDetInpainterSubprocess

        subprocess_impl = RTMDetInpainterSubprocess(
            engine_path=engine_path,
            config_path=config_path,
            weights_path=weights_path,
            inference_size=(384, 288),
            warmup=True,
        )

        # Warmup
        for _ in range(3):
            _ = subprocess_impl.inpaint(test_img)

        # Benchmark
        subprocess_times = []
        for _ in range(num_iters):
            start = time.perf_counter()
            _ = subprocess_impl.inpaint(test_img)
            subprocess_times.append((time.perf_counter() - start) * 1000)

        subprocess_mean = np.mean(subprocess_times)
        subprocess_fps = 1000 / subprocess_mean
        print(f"  Subprocess TensorRT: {subprocess_mean:.2f} ms ({subprocess_fps:.1f} FPS)")

        subprocess_impl.shutdown()

        # Compare
        if original_mean is not None:
            speedup = original_mean / subprocess_mean
            print(f"\n[Comparison]")
            print(f"  Speedup: {speedup:.2f}x")
            print(f"  FPS improvement: {original_fps:.1f} -> {subprocess_fps:.1f}")

        return True

    except Exception as e:
        print(f"[fail] Subprocess test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("Subprocess TensorRT Inpainter Test Suite")
    print("=" * 60)

    results = {
        "TRT Engine Load": test_trt_subprocess_client(),
        "Subprocess Communication": test_subprocess_communication(),
        "Full Inpainter": test_full_inpainter(),
        "Performance Comparison": test_comparison_with_original(),
    }

    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    for name, passed in results.items():
        status = "[PASS]" if passed else "[FAIL/SKIP]"
        print(f"  {status} {name}")

    all_passed = all(results.values())
    print("\n" + ("All tests passed!" if all_passed else "Some tests failed or were skipped."))

    return 0 if all_passed else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
