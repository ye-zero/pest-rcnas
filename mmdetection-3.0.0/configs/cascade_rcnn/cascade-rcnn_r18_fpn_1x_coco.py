_base_ = [
    '../_base_/models/cascade-rcnn_r18_fpn.py',
    '../_base_/datasets/coco_detection_24.py',
    '../_base_/schedules/schedule_2x.py', '../_base_/default_runtime.py'
]
optim_wrapper = dict(
    type='OptimWrapper',
    # optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001))
    # optimizer=dict(type='SGD', lr=0.0001, momentum=0.9, weight_decay=0.0001))
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001))