_base_ = ['./ofa_mobilenet_supernet_32xb64_in1k.py']

# train_cfg = dict(
#     _delete_=True,
#     type='mmrazor.EvolutionSearchLoop',
#     dataloader=_base_.val_dataloader,
#     evaluator=_base_.val_evaluator,
#     max_epochs=1,
#     num_candidates=2,
#     top_k=1,
#     num_mutation=1,
#     num_crossover=1,
#     mutate_prob=0.1,
#     calibrate_sample_num=4096,
#     constraints_range=dict(flops=(0., 700.)),
#     score_key='accuracy/top1')


train_cfg = dict(
    _delete_=True,
    type='mmrazor.EvolutionSearchLoop',
    dataloader=_base_.val_dataloader,
    evaluator=_base_.val_evaluator,
    max_epochs=20,
    num_candidates=50,
    top_k=10,
    num_mutation=25,
    num_crossover=25,
    mutate_prob=0.1,
    calibrate_sample_num=4096,
    # constraints_range=dict(flops=(0., 700.)),
    # constraints_range=dict(params=(0, 55),flops=(0, 700)),
    # constraints_range=dict(params=(0, 3),flops=(0, 330)),
    # predictor_cfg=dict(
    #     type='mmrazor.MetricPredictor',
    #     train_samples=20,
    #     handler_cfg=dict(type='mmrazor.GaussProcessHandler')),
# )
    score_key='accuracy/top1')