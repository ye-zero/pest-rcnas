_base_ = ['./spos_shufflenet_supernet_8xb128_in1k.py']

model = dict(norm_training=True)

train_cfg = dict(
    _delete_=True,
    type='mmrazor.EvolutionSearchLoop',
    dataloader=_base_.val_dataloader,
    evaluator=_base_.val_evaluator,
    # max_epochs=20,
    max_epochs=1,
    num_candidates=50,
    top_k=10,
    num_mutation=25,
    num_crossover=25,
    mutate_prob=0.1,
    # constraints_range=dict(flops=(0., 360.)),
    constraints_range=dict(params=(0, 3),flops=(0, 330)),
    predictor_cfg=dict(
        type='mmrazor.MetricPredictor',
        # train_samples=20,
        train_samples=1,
        # handler_cfg=dict(type='mmrazor.GaussProcessHandler')),
        # handler_cfg=dict(type='mmrazor.MLPHandler')),
        # handler_cfg=dict(type='mmrazor.CartsHandler')),
        handler_cfg=dict(type='mmrazor.RBFHandler')),
)
