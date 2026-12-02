_base_ = [
    '/media/yy/ubuntu/pycharm/mmrazor-1.0.0/mmdetection-3.0.0/configs/nas_fcos/nas-fcos_r50-caffe_fpn_fcoshead-gn-head_4xb4-1x_coco.py'
]

# model
model = dict(
    backbone=dict(
        depth=18,
        init_cfg=dict(type='Pretrained', checkpoint='torchvision://resnet18')),
    neck=dict(in_channels=[64, 128, 256, 512]))
optim_wrapper = dict(
    # optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001))
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001))

# TODO: support auto scaling lr
# NOTE: `auto_scale_lr` is for automatically scaling LR,
# USER SHOULD NOT CHANGE ITS VALUES.
# base_batch_size = (8 GPUs) x (2 samples per GPU)
# auto_scale_lr = dict(base_batch_size=16)
