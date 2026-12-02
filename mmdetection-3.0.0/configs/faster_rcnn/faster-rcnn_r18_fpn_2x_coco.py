_base_ = [
    '../_base_/models/faster-rcnn_r18_fpn.py',
    '../_base_/datasets/coco_detection_31.py',
    '../_base_/schedules/schedule_2x.py', '../_base_/default_runtime.py'
]
# optim_wrapper = dict(
#     # optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001))
#     # optimizer=dict(type='SGD', lr=0.0001, momentum=0.9, weight_decay=0.0001))
#     optimizer = dict(type='Adam', lr=0.0001,weight_decay=0.0001))
# load_from = '/media/yy/ubuntu/pycharm/mmrazor-1.0.0/work_dirs/faster-rcnn_r18_fpn_2x_coco/epoch_24.pth'
resume = True