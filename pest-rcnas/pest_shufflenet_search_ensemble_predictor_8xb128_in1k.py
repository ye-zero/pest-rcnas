_base_ = ['./pest_shufflenet_supernet_8xb128_in1k.py']

model = dict(norm_training=True)

train_cfg = dict(
    _delete_=True,
    type='mmrazor.EvolutionSearchLoop',
    dataloader=_base_.val_dataloader,
    evaluator=_base_.val_evaluator,

    # Evolutionary search parameters
    max_epochs=20,
    num_candidates=50,
    top_k=10,
    num_mutation=25,
    num_crossover=25,
    mutate_prob=0.1,

    # Resource constraints
    constraints_range=dict(params=(0, 3), flops=(0, 330)),

    # Stacking ensemble predictor
    predictor_cfg=dict(
        type='mmrazor.MetricPredictor',
        train_samples=20,
        handler_cfg=dict(
            type='mmrazor.StackingEnsembleHandler',
            cv_folds=5,

            # 3 base learner types
            base_handlers=[
                dict(type='RBFHandler'),
                dict(type='CartsHandler'),
                dict(type='GaussProcessHandler'),
            ],

            # meta learner type
            meta_handler=dict(type='MLPHandler'),
        )
    ),
)
