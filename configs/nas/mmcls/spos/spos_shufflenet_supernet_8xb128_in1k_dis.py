_base_ = [
    'mmrazor::_base_/settings/imagenet_bs1024_spos.py',
    'mmrazor::_base_/nas_backbones/spos_shufflenet_supernet.py',
    'mmcls::_base_/default_runtime.py',
]

# model
supernet = dict(
    _scope_='mmcls',
    type='ImageClassifier',
    data_preprocessor=_base_.preprocess_cfg,
    backbone=_base_.nas_backbone,
    neck=dict(type='GlobalAveragePooling'),
    head=dict(
        type='LinearClsHead',
        # num_classes=1000,
        num_classes=60,
        # num_classes=11,
        # num_classes=102,
        in_channels=1024,
        loss=dict(
            type='LabelSmoothLoss',
            # num_classes=1000,
            num_classes=60,
            # num_classes=11,
            # num_classes=102,
            label_smooth_val=0.1,
            mode='original',
            loss_weight=1.0),
        # topk=(1)))   
        topk=(1, 5)))

model = dict(
    type='mmrazor.SPOS',
    architecture=supernet,
    distiller=dict(
        type='ConfigurableDistiller',
        teacher_recorders=dict(
            fc=dict(type='ModuleOutputs', source='head.fc')),
        student_recorders=dict(
            fc=dict(type='ModuleOutputs', source='head.fc')),
        distill_losses=dict(
            loss_kl=dict(type='KLDivergence', tau=1, loss_weight=1)),
        loss_forward_mappings=dict(
            loss_kl=dict(
                preds_S=dict(recorder='fc', from_student=True),
                preds_T=dict(recorder='fc', from_student=False)))),
    mutator=dict(type='mmrazor.NasMutator'))


find_unused_parameters = True



# model = dict(
#     _scope_='mmrazor',
#     type='BigNAS',
#     drop_path_rate=0.2,
#     backbone_dropout_stages=[6, 7],
#     architecture=supernet,
#     distiller=dict(
#         type='ConfigurableDistiller',
#         teacher_recorders=dict(
#             fc=dict(type='ModuleOutputs', source='head.fc')),
#         student_recorders=dict(
#             fc=dict(type='ModuleOutputs', source='head.fc')),
#         distill_losses=dict(
#             loss_kl=dict(type='KLDivergence', tau=1, loss_weight=1)),
#         loss_forward_mappings=dict(
#             loss_kl=dict(
#                 preds_S=dict(recorder='fc', from_student=True),
#                 preds_T=dict(recorder='fc', from_student=False)))),
#     # mutators=dict(type='mmrazor.NasMutator'))
#     mutator=dict(type='mmrazor.NasMutator'))