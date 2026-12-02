_base_ = ['./ld_r50-gflv1-r50_fpn_1x_coco.py',
        '/media/yy/ubuntu/pycharm/mmrazor-1.0.0/configs/_base_/nas_backbones/spos_shufflenet_supernet.py'
        ]


_base_.nas_backbone.out_indices = (0, 1, 2, 3)
_base_.nas_backbone.with_last_layer = False
nas_backbone = dict(
    # use mmrazor's build_func
    type='mmrazor.sub_model',
    cfg=_base_.nas_backbone,
    fix_subnet='/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/pest_shufflenet_search_ensemble_predictor_8xb128_in1k/best_fix_subnet.yaml',
    extra_prefix='backbone.')


_base_.model.backbone = nas_backbone
_base_.model.neck.in_channels = [64, 160, 320, 640]