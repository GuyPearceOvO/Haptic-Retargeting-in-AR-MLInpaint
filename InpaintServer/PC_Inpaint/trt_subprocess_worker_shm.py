"""TensorRT subprocess worker using shared memory (Windows compatible).

This script runs as a separate process to avoid GPU memory conflicts
between TensorRT (pycuda) and PyTorch (cuDNN).

Communication is done via shared memory for low-latency IPC.

Usage (as subprocess):
    python trt_subprocess_worker_shm.py \
        --engine weights/rtmdet-ins_s_arm_only_backbone.engine \
        --shm-name-prefix trt_worker
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from multiprocessing import shared_memory
import numpy as np


def load_tensorrt_engine(engine_path: str):
    """Load TensorRT engine and create execution context."""
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401

    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f:
        engine_data = f.read()
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_data)
    if engine is None:
        raise RuntimeError(f"Failed to load TensorRT engine: {engine_path}")

    context = engine.create_execution_context()
    return engine, context, cuda, trt


def get_engine_io_info(engine, context, trt) -> Tuple[Dict, Dict]:
    """Get input/output tensor information from engine."""
    inputs = {}
    outputs = {}

    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(context.get_tensor_shape(name))
        dtype = trt.nptype(engine.get_tensor_dtype(name))
        mode = engine.get_tensor_mode(name)

        info = {
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "size_bytes": int(np.prod(shape)) * np.dtype(dtype).itemsize,
            "size_elements": int(np.prod(shape)),
        }

        if mode == trt.TensorIOMode.INPUT:
            inputs[name] = info
        else:
            outputs[name] = info

    return inputs, outputs


def allocate_buffers(inputs: Dict, outputs: Dict, cuda) -> Tuple[Dict, Dict, Dict]:
    """Allocate device memory for inputs and outputs."""
    d_inputs = {}
    d_outputs = {}
    h_outputs = {}

    for name, info in inputs.items():
        d_inputs[name] = cuda.mem_alloc(info["size_bytes"])

    for name, info in outputs.items():
        d_outputs[name] = cuda.mem_alloc(info["size_bytes"])
        h_outputs[name] = np.empty(info["shape"], dtype=info["dtype"])

    return d_inputs, d_outputs, h_outputs


def run_inference(
    inp: np.ndarray,
    engine,
    context,
    cuda,
    d_inputs: Dict,
    d_outputs: Dict,
    h_outputs: Dict,
    inputs_info: Dict,
    outputs_info: Dict,
    stream,
) -> Dict[str, np.ndarray]:
    """Run TensorRT inference."""
    input_name = list(inputs_info.keys())[0]
    input_info = inputs_info[input_name]

    inp = np.ascontiguousarray(inp.astype(input_info["dtype"]))

    cuda.memcpy_htod_async(d_inputs[input_name], inp, stream)

    context.set_tensor_address(input_name, int(d_inputs[input_name]))
    for name, d_out in d_outputs.items():
        context.set_tensor_address(name, int(d_out))

    context.execute_async_v3(stream.handle)

    for name, d_out in d_outputs.items():
        cuda.memcpy_dtoh_async(h_outputs[name], d_out, stream)

    stream.synchronize()

    return {k: v.copy() for k, v in h_outputs.items()}


def worker_main(engine_path: str, shm_name_prefix: str):
    """Main worker loop using shared memory."""
    print(f"[TRT-Worker-SHM] Starting with engine: {engine_path}", flush=True)
    print(f"[TRT-Worker-SHM] Shared memory prefix: {shm_name_prefix}", flush=True)

    # Load engine
    engine, context, cuda, trt = load_tensorrt_engine(engine_path)
    inputs_info, outputs_info = get_engine_io_info(engine, context, trt)
    d_inputs, d_outputs, h_outputs = allocate_buffers(inputs_info, outputs_info, cuda)
    stream = cuda.Stream()

    input_name = list(inputs_info.keys())[0]
    input_info = inputs_info[input_name]
    input_shape = input_info["shape"]
    input_dtype = input_info["dtype"]
    input_size_bytes = input_info["size_bytes"]

    # Calculate total output size
    total_output_size = sum(info["size_bytes"] for info in outputs_info.values())

    print(f"[TRT-Worker-SHM] Input: {input_name}, shape={input_shape}, size={input_size_bytes} bytes", flush=True)
    print(f"[TRT-Worker-SHM] Outputs: {list(outputs_info.keys())}, total size={total_output_size} bytes", flush=True)

    # Connect to shared memory
    shm_input_name = f"{shm_name_prefix}_input"
    shm_output_name = f"{shm_name_prefix}_output"
    shm_meta_name = f"{shm_name_prefix}_meta"
    shm_flags_name = f"{shm_name_prefix}_flags"
    sem_meta_ready_name = f"{shm_name_prefix}_meta_ready"

    print(f"[TRT-Worker-SHM] Connecting to shared memory...", flush=True)

    # Wait for shared memory to be created by main process
    max_wait = 30  # seconds
    wait_interval = 0.1
    waited = 0.0

    shm_input = None
    shm_output = None
    shm_meta = None
    shm_flags = None
    sem_meta_ready = None

    while waited < max_wait:
        try:
            shm_input = shared_memory.SharedMemory(name=shm_input_name, create=False)
            # Output shared memory might not exist yet (will be created after metadata is sent)
            try:
                shm_output = shared_memory.SharedMemory(name=shm_output_name, create=False)
            except FileNotFoundError:
                shm_output = None  # Will be created later
            try:
                shm_flags = shared_memory.SharedMemory(name=shm_flags_name, create=False)
            except FileNotFoundError:
                shm_flags = None  # Will be created later
            # Note: sem_meta_ready is not used in this version, metadata is sent via shared memory
            break
        except FileNotFoundError:
            time.sleep(wait_interval)
            waited += wait_interval
            if waited >= max_wait:
                raise RuntimeError(f"Failed to connect to shared memory after {max_wait}s")

    print(f"[TRT-Worker-SHM] Connected to shared memory", flush=True)

    # Send metadata to main process
    meta = {
        "input_shape": list(input_shape),
        "input_dtype": np.dtype(input_dtype).name,
        "outputs": [
            {
                "name": name,
                "shape": list(info["shape"]),
                "dtype": np.dtype(info["dtype"]).name,
                "size_bytes": info["size_bytes"],
            }
            for name, info in sorted(outputs_info.items())
        ],
    }
    meta_json = json.dumps(meta).encode('utf-8')
    meta_size = len(meta_json) + 1  # +1 for null terminator

    # Create or connect to metadata shared memory
    try:
        shm_meta = shared_memory.SharedMemory(name=shm_meta_name, create=True, size=max(64 * 1024, meta_size))
    except FileExistsError:
        shm_meta = shared_memory.SharedMemory(name=shm_meta_name, create=False)

    # Write metadata
    meta_buf = bytearray(shm_meta.buf)
    meta_buf[:len(meta_json)] = meta_json
    meta_buf[len(meta_json)] = 0  # Null terminator
    shm_meta.buf[:len(meta_buf)] = meta_buf

    print(f"[TRT-Worker-SHM] Metadata sent", flush=True)

    # Wait for output shared memory to be recreated with correct size
    # The main process will recreate it after reading metadata
    if shm_output is None:
        waited = 0.0
        while waited < max_wait:
            try:
                shm_output = shared_memory.SharedMemory(name=shm_output_name, create=False)
                # Verify it's the correct size (should be recreated by main process)
                if shm_output.size >= total_output_size:
                    break
                else:
                    # Size is wrong, wait for it to be recreated
                    shm_output.close()
                    shm_output = None
                    time.sleep(wait_interval)
                    waited += wait_interval
            except FileNotFoundError:
                time.sleep(wait_interval)
                waited += wait_interval
            if waited >= max_wait:
                raise RuntimeError(f"Failed to connect to output shared memory after {max_wait}s")

    # Warmup
    dummy_input = np.zeros(input_shape, dtype=input_dtype)
    _ = run_inference(
        dummy_input, engine, context, cuda,
        d_inputs, d_outputs, h_outputs,
        inputs_info, outputs_info, stream
    )
    print("[TRT-Worker-SHM] Warmup complete", flush=True)

    running = True

    def signal_handler(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    frame_count = 0

    try:
        while running:
            # Check for shutdown signal (flag[2])
            if shm_flags:
                flags = np.ndarray((3,), dtype=np.int32, buffer=shm_flags.buf)
                if flags[2] == 1:  # shutdown flag
                    print("[TRT-Worker-SHM] Shutdown signal received", flush=True)
                    break

            # Wait for input data to be ready (poll flag[0])
            # Use busy-wait with occasional sleep for better performance
            if shm_flags:
                flags = np.ndarray((3,), dtype=np.int32, buffer=shm_flags.buf)
                if flags[0] == 0:  # input not ready
                    # Busy-wait for first 100 iterations, then sleep briefly
                    poll_count = getattr(worker_main, '_poll_count', 0)
                    worker_main._poll_count = poll_count + 1
                    if poll_count < 100:
                        continue  # Busy-wait (check flag immediately)
                    elif poll_count < 1000:
                        time.sleep(0.0001)  # 0.1ms for medium wait
                    else:
                        time.sleep(0.001)  # 1ms for long wait
                    continue
                else:
                    worker_main._poll_count = 0  # Reset on success
            else:
                time.sleep(0.001)
                continue

            # Read input from shared memory
            input_array = np.ndarray(input_shape, dtype=input_dtype, buffer=shm_input.buf)
            inp = input_array.copy()  # Copy to avoid issues with shared memory

            # Run inference
            outputs = run_inference(
                inp, engine, context, cuda,
                d_inputs, d_outputs, h_outputs,
                inputs_info, outputs_info, stream
            )

            # Write outputs to shared memory
            output_offset = 0
            for name in sorted(outputs_info.keys()):
                output_data = outputs[name]
                output_info = outputs_info[name]
                output_size = output_info["size_bytes"]

                # Write to shared memory
                output_array = np.ndarray(
                    output_info["shape"],
                    dtype=output_info["dtype"],
                    buffer=shm_output.buf[output_offset:output_offset + output_size]
                )
                output_array[:] = output_data[:]

                output_offset += output_size

            # Signal that output is ready (set flag[1] = 1)
            if shm_flags:
                flags = np.ndarray((3,), dtype=np.int32, buffer=shm_flags.buf)
                flags[1] = 1  # output_ready = 1

            frame_count += 1
            if frame_count % 100 == 0:
                print(f"[TRT-Worker-SHM] Processed {frame_count} frames", flush=True)

    except KeyboardInterrupt:
        print("[TRT-Worker-SHM] Interrupted", flush=True)
    except Exception as e:
        print(f"[TRT-Worker-SHM] Error: {e}", flush=True)
        import traceback
        traceback.print_exc()
    finally:
        # Cleanup
        if shm_input:
            shm_input.close()
        if shm_output:
            shm_output.close()
        if shm_flags:
            shm_flags.close()
        if shm_meta:
            try:
                shm_meta.close()
                shm_meta.unlink()
            except:
                pass
        print(f"[TRT-Worker-SHM] Shutdown complete after {frame_count} frames", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="TensorRT subprocess worker (shared memory)")
    parser.add_argument("--engine", required=True, help="Path to TensorRT engine")
    parser.add_argument("--shm-name-prefix", default="trt_worker", help="Prefix for shared memory names")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    worker_main(engine_path=args.engine, shm_name_prefix=args.shm_name_prefix)

