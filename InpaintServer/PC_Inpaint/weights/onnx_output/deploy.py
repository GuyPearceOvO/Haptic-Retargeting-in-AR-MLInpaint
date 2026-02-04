
_base_ = ['mmdeploy::mmdet/instance-seg/instance-seg_onnxruntime_dynamic.py']

onnx_config = dict(
    type='onnx',
    export_params=True,
    keep_initializers_as_inputs=False,
    opset_version=11,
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

backend_config = dict(type='onnxruntime')
