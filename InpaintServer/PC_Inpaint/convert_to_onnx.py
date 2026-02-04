"""Convert RTMDet-Ins model from PyTorch to ONNX format.

This script exports the RTMDet instance segmentation model to ONNX format
for faster inference using ONNX Runtime.

Usage:
    python convert_to_onnx.py \
        --config config/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800.py \
        --weights weights/rtmdet-ins_s_mhpv1_arm_only_v2_maskboost_800/best_coco_segm_mAP_epoch_10.pth \
        --output weights/rtmdet-ins_s_arm_only.onnx \
        --input-shape 384 288

Requirements:
    pip install mmdeploy mmdeploy-runtime-gpu onnx onnxruntime-gpu
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import torch


def export_rtmdet_to_onnx(
    config_path: str,
    weights_path: str,
    output_path: str,
    input_shape: Tuple[int, int] = (384, 288),
    opset_version: int = 11,
    simplify: bool = True,
    dynamic_batch: bool = False,
) -> str:
    """Export RTMDet model to ONNX format.
    
    Args:
        config_path: Path to mmdet config file
        weights_path: Path to model weights (.pth)
        output_path: Output ONNX file path
        input_shape: (width, height) for input tensor
        opset_version: ONNX opset version
        simplify: Whether to simplify ONNX model
        dynamic_batch: Whether to use dynamic batch size
        
    Returns:
        Path to exported ONNX file
    """
    try:
        from mmdeploy.apis import torch2onnx
        from mmdeploy.backend.sdk.export_info import export2SDK
        print("[info] Using mmdeploy for ONNX export")
        use_mmdeploy = True
    except ImportError:
        print("[warn] mmdeploy not found, using manual export method")
        use_mmdeploy = False
    
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if use_mmdeploy:
        return _export_with_mmdeploy(
            config_path, weights_path, output_path, 
            input_shape, opset_version
        )
    else:
        return _export_manual(
            config_path, weights_path, output_path,
            input_shape, opset_version, simplify, dynamic_batch
        )


def _export_with_mmdeploy(
    config_path: str,
    weights_path: str,
    output_path: str,
    input_shape: Tuple[int, int],
    opset_version: int,
) -> str:
    """Export using mmdeploy (recommended method)."""
    from mmdeploy.apis import torch2onnx
    from mmdeploy.utils import get_input_shape, load_config
    import tempfile
    
    # Create mmdeploy config for ONNX export
    deploy_cfg_content = f"""
_base_ = ['mmdeploy::mmdet/instance-seg/instance-seg_onnxruntime_dynamic.py']

onnx_config = dict(
    type='onnx',
    export_params=True,
    keep_initializers_as_inputs=False,
    opset_version={opset_version},
    save_file='end2end.onnx',
    input_names=['input'],
    output_names=['dets', 'labels', 'masks'],
    input_shape=None,
    optimize=True,
)

codebase_config = dict(
    type='mmdet',
    task='InstanceSegmentation',
    model_type='end2end',
    post_processing=dict(
        score_threshold=0.05,
        confidence_threshold=0.005,
        iou_threshold=0.5,
        max_output_boxes_per_class=100,
        pre_top_k=1000,
        keep_top_k=100,
        background_label_id=-1,
    )
)

backend_config = dict(
    type='onnxruntime',
)
"""
    
    # Create a dummy image for export
    w, h = input_shape
    dummy_img_path = Path(output_path).parent / "dummy_input.jpg"
    dummy_img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    import cv2
    cv2.imwrite(str(dummy_img_path), dummy_img)
    
    # Write temp deploy config
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
        f.write(deploy_cfg_content)
        deploy_cfg_path = f.name
    
    try:
        work_dir = str(Path(output_path).parent)
        torch2onnx(
            img=str(dummy_img_path),
            work_dir=work_dir,
            save_file=Path(output_path).name,
            deploy_cfg=deploy_cfg_path,
            model_cfg=config_path,
            model_checkpoint=weights_path,
            device='cuda:0',
        )
        print(f"[success] ONNX model exported to: {output_path}")
    finally:
        os.unlink(deploy_cfg_path)
        if dummy_img_path.exists():
            dummy_img_path.unlink()
    
    return output_path


def _export_manual(
    config_path: str,
    weights_path: str,
    output_path: str,
    input_shape: Tuple[int, int],
    opset_version: int,
    simplify: bool,
    dynamic_batch: bool,
) -> str:
    """Manual export using mmdet + torch.onnx.export."""
    from mmdet.apis import init_detector
    import onnx
    
    print(f"[info] Loading model from {weights_path}")
    model = init_detector(config_path, weights_path, device='cuda:0')
    model.eval()
    
    # Get backbone and neck for feature extraction
    w, h = input_shape
    dummy_input = torch.randn(1, 3, h, w).cuda()
    
    # For RTMDet, we need to export the full model
    # This is more complex due to the mask head
    print(f"[info] Exporting with input shape: (1, 3, {h}, {w})")
    
    # Create a wrapper class for cleaner export
    class RTMDetWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            
        def forward(self, x):
            # Extract features
            feats = self.model.backbone(x)
            if hasattr(self.model, 'neck') and self.model.neck is not None:
                feats = self.model.neck(feats)
            
            # Get bbox head outputs
            cls_scores, bbox_preds, kernel_preds, mask_feats = [], [], [], []
            
            # For RTMDet-Ins, the head structure is different
            head = self.model.bbox_head
            
            for i, feat in enumerate(feats):
                cls_score, bbox_pred = head.forward_single(feat, i)
                cls_scores.append(cls_score)
                bbox_preds.append(bbox_pred)
            
            return cls_scores, bbox_preds
    
    wrapper = RTMDetWrapper(model)
    wrapper.eval()
    
    # Set dynamic axes if needed
    if dynamic_batch:
        dynamic_axes = {
            'input': {0: 'batch_size'},
        }
    else:
        dynamic_axes = None
    
    try:
        torch.onnx.export(
            wrapper,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['cls_scores', 'bbox_preds'],
            dynamic_axes=dynamic_axes,
            verbose=False,
        )
        print(f"[info] Initial ONNX export complete")
        
        # Simplify if requested
        if simplify:
            try:
                import onnxsim
                print("[info] Simplifying ONNX model...")
                model_onnx = onnx.load(output_path)
                model_onnx, check = onnxsim.simplify(model_onnx)
                if check:
                    onnx.save(model_onnx, output_path)
                    print("[info] ONNX model simplified successfully")
                else:
                    print("[warn] ONNX simplification check failed, using original")
            except ImportError:
                print("[warn] onnx-simplifier not installed, skipping simplification")
        
        # Verify the model
        model_onnx = onnx.load(output_path)
        onnx.checker.check_model(model_onnx)
        print(f"[success] ONNX model verified and saved to: {output_path}")
        
    except Exception as e:
        print(f"[error] Manual export failed: {e}")
        print("[info] Trying alternative export method with mmdet deploy tools...")
        return _export_with_mmdet_deploy_tools(
            config_path, weights_path, output_path, input_shape
        )
    
    return output_path


def _export_with_mmdet_deploy_tools(
    config_path: str,
    weights_path: str,
    output_path: str,
    input_shape: Tuple[int, int],
) -> str:
    """Alternative export using mmdet's built-in deployment tools."""
    try:
        from mmdet.apis import init_detector
        from mmdet.utils import register_all_modules
        
        register_all_modules()
        
        print("[info] Attempting export with mmdet deployment API...")
        
        # This approach creates a simplified end-to-end model
        model = init_detector(config_path, weights_path, device='cuda:0')
        model.eval()
        
        w, h = input_shape
        
        # For end-to-end deployment, we'll create a simple feature extractor
        # The full instance segmentation pipeline is complex for ONNX
        print(f"[info] Creating feature extraction ONNX for input ({w}, {h})")
        
        class FeatureExtractor(torch.nn.Module):
            def __init__(self, backbone, neck=None):
                super().__init__()
                self.backbone = backbone
                self.neck = neck
                
            def forward(self, x):
                feats = self.backbone(x)
                if self.neck is not None:
                    feats = self.neck(feats)
                return feats
        
        extractor = FeatureExtractor(model.backbone, model.neck)
        extractor.eval()
        
        dummy_input = torch.randn(1, 3, h, w).cuda()
        
        # Export backbone+neck
        backbone_path = output_path.replace('.onnx', '_backbone.onnx')
        torch.onnx.export(
            extractor,
            dummy_input,
            backbone_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['feat0', 'feat1', 'feat2'],
            verbose=False,
        )
        print(f"[success] Feature extractor exported to: {backbone_path}")
        
        return backbone_path
        
    except Exception as e:
        print(f"[error] All export methods failed: {e}")
        raise


def verify_onnx_model(onnx_path: str, input_shape: Tuple[int, int]) -> bool:
    """Verify ONNX model can run inference."""
    try:
        import onnxruntime as ort
        
        print(f"[info] Verifying ONNX model: {onnx_path}")
        
        # Create session
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(onnx_path, providers=providers)
        
        # Get input info
        input_info = session.get_inputs()[0]
        print(f"[info] Input name: {input_info.name}")
        print(f"[info] Input shape: {input_info.shape}")
        print(f"[info] Input type: {input_info.type}")
        
        # Run test inference
        w, h = input_shape
        test_input = np.random.randn(1, 3, h, w).astype(np.float32)
        
        outputs = session.run(None, {input_info.name: test_input})
        
        print(f"[info] Number of outputs: {len(outputs)}")
        for i, out in enumerate(outputs):
            print(f"[info] Output {i} shape: {out.shape}")
        
        print("[success] ONNX model verification passed!")
        return True
        
    except Exception as e:
        print(f"[error] ONNX verification failed: {e}")
        return False


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert RTMDet model to ONNX")
    parser.add_argument("--config", required=True, help="Path to mmdet config file")
    parser.add_argument("--weights", required=True, help="Path to model weights (.pth)")
    parser.add_argument("--output", required=True, help="Output ONNX file path")
    parser.add_argument("--input-shape", nargs=2, type=int, default=[384, 288],
                        metavar=('WIDTH', 'HEIGHT'), help="Input shape (width height)")
    parser.add_argument("--opset", type=int, default=11, help="ONNX opset version")
    parser.add_argument("--no-simplify", action="store_true", help="Skip ONNX simplification")
    parser.add_argument("--dynamic-batch", action="store_true", help="Enable dynamic batch size")
    parser.add_argument("--verify", action="store_true", help="Verify exported model")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    
    input_shape = tuple(args.input_shape)
    
    print("=" * 60)
    print("RTMDet to ONNX Conversion")
    print("=" * 60)
    print(f"Config:      {args.config}")
    print(f"Weights:     {args.weights}")
    print(f"Output:      {args.output}")
    print(f"Input Shape: {input_shape}")
    print(f"Opset:       {args.opset}")
    print("=" * 60)
    
    output_path = export_rtmdet_to_onnx(
        config_path=args.config,
        weights_path=args.weights,
        output_path=args.output,
        input_shape=input_shape,
        opset_version=args.opset,
        simplify=not args.no_simplify,
        dynamic_batch=args.dynamic_batch,
    )
    
    if args.verify:
        verify_onnx_model(output_path, input_shape)


if __name__ == "__main__":
    main()

