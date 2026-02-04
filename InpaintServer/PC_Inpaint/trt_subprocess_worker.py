"""TensorRT subprocess worker for isolated GPU inference (Windows compatible).

This script runs as a separate process to avoid GPU memory conflicts
between TensorRT (pycuda) and PyTorch (cuDNN).

Communication is done via TCP socket for cross-platform compatibility.

Usage (as subprocess):
    python trt_subprocess_worker.py \
        --engine weights/rtmdet-ins_s_arm_only_backbone.engine \
        --port 15566

Protocol:
    1. Worker starts TCP server on specified port
    2. Main process connects as client
    3. Main process sends: 4-byte length + preprocessed image data
    4. Worker runs TensorRT inference
    5. Worker sends: 4-byte length + serialized feature maps
"""
from __future__ import annotations

import argparse
import signal
import socket
import struct
import sys
from typing import Dict, List, Tuple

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


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exactly 'size' bytes from socket."""
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(min(size - len(data), 65536))
        if not chunk:
            raise ConnectionError("Connection closed")
        data.extend(chunk)
    return bytes(data)


def worker_main(engine_path: str, port: int):
    """Main worker loop using TCP socket."""
    print(f"[TRT-Worker] Starting with engine: {engine_path}", flush=True)
    print(f"[TRT-Worker] Port: {port}", flush=True)

    # Load engine
    engine, context, cuda, trt = load_tensorrt_engine(engine_path)
    inputs_info, outputs_info = get_engine_io_info(engine, context, trt)
    d_inputs, d_outputs, h_outputs = allocate_buffers(inputs_info, outputs_info, cuda)
    stream = cuda.Stream()

    input_name = list(inputs_info.keys())[0]
    input_info = inputs_info[input_name]
    input_shape = input_info["shape"]
    input_dtype = input_info["dtype"]

    print(f"[TRT-Worker] Input: {input_name}, shape={input_shape}", flush=True)
    print(f"[TRT-Worker] Outputs: {list(outputs_info.keys())}", flush=True)

    # Warmup
    dummy_input = np.zeros(input_shape, dtype=input_dtype)
    _ = run_inference(
        dummy_input, engine, context, cuda,
        d_inputs, d_outputs, h_outputs,
        inputs_info, outputs_info, stream
    )
    print("[TRT-Worker] Warmup complete", flush=True)

    # Start TCP server
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", port))
    server.listen(1)
    print(f"[TRT-Worker] Listening on 127.0.0.1:{port}", flush=True)

    # Prepare output info to send to client
    output_info_parts = []
    for name in sorted(outputs_info.keys()):
        info = outputs_info[name]
        output_info_parts.append({
            "name": name,
            "shape": info["shape"],
            "dtype": np.dtype(info["dtype"]).name,
            "size_bytes": info["size_bytes"],
        })

    running = True

    def signal_handler(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    while running:
        try:
            server.settimeout(1.0)
            try:
                conn, addr = server.accept()
            except socket.timeout:
                continue

            print(f"[TRT-Worker] Client connected from {addr}", flush=True)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            # Send output info as JSON
            import json
            info_json = json.dumps({
                "input_shape": list(input_shape),
                "input_dtype": np.dtype(input_dtype).name,
                "outputs": output_info_parts,
            }).encode("utf-8")
            conn.sendall(struct.pack("!I", len(info_json)))
            conn.sendall(info_json)

            frame_count = 0
            while running:
                try:
                    # Receive input data length
                    len_data = recv_exact(conn, 4)
                    data_len = struct.unpack("!I", len_data)[0]

                    if data_len == 0:
                        print("[TRT-Worker] Shutdown signal received", flush=True)
                        break

                    # Receive input data
                    input_data = recv_exact(conn, data_len)
                    inp = np.frombuffer(input_data, dtype=input_dtype).reshape(input_shape)

                    # Run inference
                    outputs = run_inference(
                        inp, engine, context, cuda,
                        d_inputs, d_outputs, h_outputs,
                        inputs_info, outputs_info, stream
                    )

                    # Serialize and send outputs
                    output_data = b""
                    for name in sorted(outputs.keys()):
                        output_data += outputs[name].tobytes()

                    conn.sendall(struct.pack("!I", len(output_data)))
                    conn.sendall(output_data)

                    frame_count += 1
                    if frame_count % 100 == 0:
                        print(f"[TRT-Worker] Processed {frame_count} frames", flush=True)

                except ConnectionError:
                    print(f"[TRT-Worker] Client disconnected after {frame_count} frames", flush=True)
                    break
                except Exception as e:
                    print(f"[TRT-Worker] Error: {e}", flush=True)
                    break

            conn.close()

        except Exception as e:
            print(f"[TRT-Worker] Server error: {e}", flush=True)

    server.close()
    print("[TRT-Worker] Shutdown complete", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description="TensorRT subprocess worker")
    parser.add_argument("--engine", required=True, help="Path to TensorRT engine")
    parser.add_argument("--port", type=int, default=15566, help="TCP port for IPC")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    worker_main(engine_path=args.engine, port=args.port)
