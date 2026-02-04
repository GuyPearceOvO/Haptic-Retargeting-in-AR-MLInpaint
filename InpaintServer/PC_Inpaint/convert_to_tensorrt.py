"""Convert ONNX model to TensorRT engine for optimized inference.

This script converts an ONNX model to TensorRT format for maximum
GPU inference performance.

Usage:
    python convert_to_tensorrt.py \
        --onnx weights/rtmdet-ins_s_arm_only.onnx \
        --output weights/rtmdet-ins_s_arm_only.engine \
        --fp16

Requirements:
    - NVIDIA GPU with CUDA support
    - TensorRT 8.x or higher
    - pip install tensorrt pycuda
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple, List

import numpy as np


def check_tensorrt_available() -> bool:
    """Check if TensorRT is available."""
    try:
        import tensorrt as trt
        print(f"[info] TensorRT version: {trt.__version__}")
        return True
    except ImportError:
        print("[error] TensorRT not found. Please install tensorrt:")
        print("  pip install tensorrt")
        print("  Or install from NVIDIA: https://developer.nvidia.com/tensorrt")
        return False


def build_engine_from_onnx(
    onnx_path: str,
    engine_path: str,
    fp16: bool = True,
    int8: bool = False,
    max_batch_size: int = 1,
    workspace_size_gb: float = 4.0,
    min_shape: Optional[Tuple[int, ...]] = None,
    opt_shape: Optional[Tuple[int, ...]] = None,
    max_shape: Optional[Tuple[int, ...]] = None,
    verbose: bool = False,
) -> str:
    """Build TensorRT engine from ONNX model.
    
    Args:
        onnx_path: Path to ONNX model
        engine_path: Output path for TensorRT engine
        fp16: Enable FP16 precision (recommended for RTX GPUs)
        int8: Enable INT8 precision (requires calibration data)
        max_batch_size: Maximum batch size for inference
        workspace_size_gb: GPU workspace size in GB
        min_shape: Minimum input shape for dynamic axes
        opt_shape: Optimal input shape for dynamic axes
        max_shape: Maximum input shape for dynamic axes
        verbose: Enable verbose logging
        
    Returns:
        Path to TensorRT engine file
    """
    import tensorrt as trt
    
    # Create logger
    if verbose:
        logger = trt.Logger(trt.Logger.VERBOSE)
    else:
        logger = trt.Logger(trt.Logger.INFO)
    
    # Create builder
    builder = trt.Builder(logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, logger)
    
    # Parse ONNX
    print(f"[info] Parsing ONNX model: {onnx_path}")
    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error_idx in range(parser.num_errors):
                print(f"[error] {parser.get_error(error_idx)}")
            raise RuntimeError("Failed to parse ONNX model")
    
    print(f"[info] Network has {network.num_inputs} inputs and {network.num_outputs} outputs")
    
    # Print input/output info
    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        print(f"[info] Input {i}: {input_tensor.name}, shape={input_tensor.shape}, dtype={input_tensor.dtype}")
    
    for i in range(network.num_outputs):
        output_tensor = network.get_output(i)
        print(f"[info] Output {i}: {output_tensor.name}, shape={output_tensor.shape}, dtype={output_tensor.dtype}")
    
    # Create builder config
    config = builder.create_builder_config()
    
    # Set workspace size
    workspace_bytes = int(workspace_size_gb * (1 << 30))
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    print(f"[info] Workspace size: {workspace_size_gb} GB")
    
    # Enable FP16 if supported and requested
    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("[info] FP16 mode enabled")
        else:
            print("[warn] FP16 not supported on this platform")
    
    # Enable INT8 if requested (requires calibration)
    if int8:
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            print("[info] INT8 mode enabled")
            print("[warn] INT8 requires calibration data for best accuracy")
        else:
            print("[warn] INT8 not supported on this platform")
    
    # Handle dynamic shapes if specified
    if min_shape and opt_shape and max_shape:
        profile = builder.create_optimization_profile()
        input_tensor = network.get_input(0)
        profile.set_shape(input_tensor.name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        print(f"[info] Dynamic shapes configured:")
        print(f"       min={min_shape}, opt={opt_shape}, max={max_shape}")
    
    # Build engine
    print("[info] Building TensorRT engine... (this may take several minutes)")
    serialized_engine = builder.build_serialized_network(network, config)
    
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT engine")
    
    # Save engine (TRT 10 returns IHostMemory)
    Path(engine_path).parent.mkdir(parents=True, exist_ok=True)
    engine_bytes = bytes(serialized_engine)
    with open(engine_path, 'wb') as f:
        f.write(engine_bytes)
    
    engine_size_mb = len(engine_bytes) / (1024 * 1024)
    print(f"[success] TensorRT engine saved to: {engine_path}")
    print(f"[info] Engine size: {engine_size_mb:.2f} MB")
    
    return engine_path


def verify_engine(engine_path: str, input_shape: Tuple[int, ...]) -> bool:
    """Verify TensorRT engine can run inference."""
    try:
        import tensorrt as trt
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        print(f"[info] Verifying TensorRT engine: {engine_path}")
        
        # Load engine
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f:
            engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        
        if engine is None:
            print("[error] Failed to load TensorRT engine")
            return False
        
        # Create execution context
        context = engine.create_execution_context()
        
        # Allocate memory
        batch_size, channels, height, width = input_shape
        input_size = batch_size * channels * height * width * 4  # float32
        
        # Allocate device memory
        d_input = cuda.mem_alloc(input_size)
        
        # Get output sizes and allocate
        outputs = []
        d_outputs = []
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                shape = context.get_tensor_shape(name)
                size = int(np.prod(shape)) * 4  # float32
                d_outputs.append(cuda.mem_alloc(size))
                outputs.append(np.empty(shape, dtype=np.float32))
        
        # Create test input
        h_input = np.random.randn(*input_shape).astype(np.float32)
        
        # Copy input to device
        cuda.memcpy_htod(d_input, h_input)
        
        # Set tensor addresses
        input_name = engine.get_tensor_name(0)
        context.set_tensor_address(input_name, int(d_input))
        
        output_idx = 0
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                context.set_tensor_address(name, int(d_outputs[output_idx]))
                output_idx += 1
        
        # Run inference
        stream = cuda.Stream()
        context.execute_async_v3(stream.handle)
        stream.synchronize()
        
        # Copy outputs back
        for i, d_output in enumerate(d_outputs):
            cuda.memcpy_dtoh(outputs[i], d_output)
        
        print(f"[info] Inference successful!")
        for i, out in enumerate(outputs):
            print(f"[info] Output {i} shape: {out.shape}")
        
        # Cleanup
        del context
        del engine
        
        print("[success] TensorRT engine verification passed!")
        return True
        
    except Exception as e:
        print(f"[error] TensorRT verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def benchmark_engine(
    engine_path: str,
    input_shape: Tuple[int, ...],
    warmup_runs: int = 10,
    test_runs: int = 100,
) -> dict:
    """Benchmark TensorRT engine inference speed."""
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    import time
    
    print(f"[info] Benchmarking TensorRT engine: {engine_path}")
    print(f"[info] Input shape: {input_shape}")
    print(f"[info] Warmup runs: {warmup_runs}, Test runs: {test_runs}")
    
    # Load engine
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    
    context = engine.create_execution_context()
    
    # Allocate memory
    batch_size, channels, height, width = input_shape
    input_size = batch_size * channels * height * width * 4
    d_input = cuda.mem_alloc(input_size)
    
    d_outputs = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            shape = context.get_tensor_shape(name)
            size = int(np.prod(shape)) * 4
            d_outputs.append(cuda.mem_alloc(size))
    
    # Create test input
    h_input = np.random.randn(*input_shape).astype(np.float32)
    cuda.memcpy_htod(d_input, h_input)
    
    # Set tensor addresses
    input_name = engine.get_tensor_name(0)
    context.set_tensor_address(input_name, int(d_input))
    
    output_idx = 0
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
            context.set_tensor_address(name, int(d_outputs[output_idx]))
            output_idx += 1
    
    stream = cuda.Stream()
    
    # Warmup
    print("[info] Running warmup...")
    for _ in range(warmup_runs):
        context.execute_async_v3(stream.handle)
        stream.synchronize()
    
    # Benchmark
    print("[info] Running benchmark...")
    times = []
    for _ in range(test_runs):
        start = time.perf_counter()
        context.execute_async_v3(stream.handle)
        stream.synchronize()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
    
    # Calculate statistics
    times = np.array(times)
    results = {
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'median_ms': np.median(times),
        'fps': 1000.0 / np.mean(times),
    }
    
    print("\n" + "=" * 50)
    print("Benchmark Results")
    print("=" * 50)
    print(f"Mean latency:   {results['mean_ms']:.2f} ms")
    print(f"Std deviation:  {results['std_ms']:.2f} ms")
    print(f"Min latency:    {results['min_ms']:.2f} ms")
    print(f"Max latency:    {results['max_ms']:.2f} ms")
    print(f"Median latency: {results['median_ms']:.2f} ms")
    print(f"Throughput:     {results['fps']:.1f} FPS")
    print("=" * 50)
    
    # Cleanup
    del context
    del engine
    
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert ONNX to TensorRT engine")
    parser.add_argument("--onnx", required=True, help="Path to ONNX model")
    parser.add_argument("--output", required=True, help="Output TensorRT engine path")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 precision")
    parser.add_argument("--int8", action="store_true", help="Enable INT8 precision")
    parser.add_argument("--workspace", type=float, default=4.0, help="Workspace size in GB")
    parser.add_argument("--verify", action="store_true", help="Verify exported engine")
    parser.add_argument("--benchmark", action="store_true", help="Run benchmark")
    parser.add_argument("--input-shape", nargs=4, type=int, default=[1, 3, 288, 384],
                        metavar=('B', 'C', 'H', 'W'), help="Input shape (batch channels height width)")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    
    if not check_tensorrt_available():
        sys.exit(1)
    
    input_shape = tuple(args.input_shape)
    
    print("=" * 60)
    print("ONNX to TensorRT Conversion")
    print("=" * 60)
    print(f"ONNX:        {args.onnx}")
    print(f"Output:      {args.output}")
    print(f"FP16:        {args.fp16}")
    print(f"INT8:        {args.int8}")
    print(f"Workspace:   {args.workspace} GB")
    print(f"Input Shape: {input_shape}")
    print("=" * 60)
    
    engine_path = build_engine_from_onnx(
        onnx_path=args.onnx,
        engine_path=args.output,
        fp16=args.fp16,
        int8=args.int8,
        workspace_size_gb=args.workspace,
        verbose=args.verbose,
    )
    
    if args.verify:
        verify_engine(engine_path, input_shape)
    
    if args.benchmark:
        benchmark_engine(engine_path, input_shape)


if __name__ == "__main__":
    main()

