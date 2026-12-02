# Suppose you are in mmdet and want to use the searched subnet
# as backbone for faster-rcnn, then you can just use this config.

_base_ = [
    '../_base_/models/faster-rcnn_r50_fpn.py',
    '../_base_/datasets/coco_detection_agri.py',
    '../_base_/schedules/schedule_2x.py', '../_base_/default_runtime.py',
    'mmrazor::_base_/nas_backbones/spos_shufflenet_supernet.py'
]

# _base_ = [
#     '../_base_/models/faster-rcnn_r50_fpn.py',
#     '../_base_/datasets/coco_detection.py',
#     '../_base_/schedules/schedule_1x.py', '../_base_/default_runtime.py',
#     # 'mmrazor::_base_/nas_backbones/spos_shufflenet_supernet.py'
#     '/media/yy/ubuntu/pycharm/mmrazor-1.0.0/configs/nas/mmcls/spos/spos_shufflenet_supernet_8xb128_in1k.py'
# ]

_base_.nas_backbone.out_indices = (0, 1, 2, 3)
_base_.nas_backbone.with_last_layer = False
nas_backbone = dict(
    # use mmrazor's build_func
    type='mmrazor.sub_model',
    cfg=_base_.nas_backbone,
    # fix_subnet='/path/to/your/mmrazor/configs/nas/mmcls/spos/SPOS_SUBNET.yaml',
    # fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/configs/nas/mmcls/spos/SPOS_SUBNET.yaml',
    fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/spos_shufflenet_search_8xb128_in1k-params=(0, 3),flops=(0, 330)/best_fix_subnet.yaml',
    # fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/spos_shufflenet_search_8xb128_in1k/best_fix_subnet.yaml',
    # fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/spos_shufflenet_search_predictor_8xb128_in1k-Carts/best_fix_subnet.yaml',
    # init_cfg=dict(
    #     type='Pretrained',
    #     checkpoint=  # noqa: E251
    #     # 'https://download.openmmlab.com/mmrazor/v1/detnas/detnas_subnet_frcnn_shufflenetv2_fpn_1x_coco_bbox_backbone_flops-0.34M_mAP-37.5_20220715-61d2e900_v1.pth',  # noqa: E501
    #     '/media/yy/ubuntu/detnas_subnet_frcnn_shufflenetv2_fpn_1x_coco_bbox_backbone_flops-0.34M_mAP-37.5_20220715-61d2e900_v1.pth',
    #     prefix='backbone.'
    #     # prefix='architecture.'
    #     ))
    extra_prefix='backbone.')

# _base_.model = dict(
# model = dict(
#     # _scope_='mmrazor',
#     type='mmrazor.sub_model',
#     cfg=_base_.supernet,
#     # NOTE: You can replace the yaml with the mutable_cfg searched by yourself
#     # fix_subnet='configs/nas/mmcls/spos/SPOS_SUBNET.yaml',
#     fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/spos_shufflenet_search_8xb128_in1k/best_fix_subnet.yaml',
#     # fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/spos_shufflenet_search_predictor_8xb128_in1k/best_fix_subnet.yaml',
#     init_cfg=dict(
#         type='Pretrained',
#         checkpoint=  # noqa: E251
#         '/media/yy/ubuntu/detnas_subnet_frcnn_shufflenetv2_fpn_1x_coco_bbox_backbone_flops-0.34M_mAP-37.5_20220715-61d2e900_v1.pth',  # noqa: E501
#         prefix='backbone.'))


_base_.model.backbone = nas_backbone
_base_.model.neck.in_channels = [64, 160, 320, 640]
