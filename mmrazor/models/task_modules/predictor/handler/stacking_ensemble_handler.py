# Copyright (c) OpenMMLab. All rights reserved.
import numpy as np
from sklearn.model_selection import KFold
from mmrazor.registry import TASK_UTILS
from .base_handler import BaseHandler


@TASK_UTILS.register_module()
class StackingEnsembleHandler(BaseHandler):
    """Stacking ensemble metric predictor with 5-fold cross-validation.

    Implements the two-stage stacking ensemble proposed in the paper:
    - Base learners: RBF network, CART regression tree, Gaussian Process Regression
    - Meta learner: 2-layer MLP
    All default hyperparameters are aligned with native handler interfaces and paper settings.

    Args:
        base_handlers (list[dict], optional): Configs of base learners.
            Defaults to None, uses paper's default RBF + CART + GPR setup.
        meta_handler (dict, optional): Config of meta learner.
            Defaults to None, uses paper's default MLP setup.
        cv_folds (int): Number of cross-validation folds. Defaults to 5.
    """

    def __init__(self, base_handlers=None, meta_handler=None, cv_folds=5):
        super().__init__()
        self.cv_folds = cv_folds

        # ================== Default base learners (aligned with native handlers) ==================
        default_base_handlers = [
            # 1. Radial Basis Function (thin-plate-spline kernel + linear tail)
            dict(
                type='RBFHandler',
                kernel='tps',
                tail='linear'
            ),
            # 2. Classification and Regression Tree (1000 trees)
            dict(
                type='CartsHandler',
                num_trees=1000
            ),
            # 3. Gaussian Process Regression (linear trend + gauss kernel)
            dict(
                type='GaussProcessHandler',
                regr='linear',
                corr='gauss'
            )
        ]

        # ================== Default meta learner (2-layer MLP) ==================
        default_meta_handler = dict(
            type='MLPHandler',
            epochs=100,
            data_split_ratio=0.8,
            model_cfg=dict(
                hidden_features=300,
                num_hidden_layers=2,
                act_cfg=dict(type='ReLU'),
                drop=0.0
            ),
            device='cpu'
        )

        # Merge user config with default (user config has higher priority)
        if base_handlers is None:
            self.base_handler_cfgs = default_base_handlers
        else:
            self.base_handler_cfgs = []
            for default_cfg, user_cfg in zip(default_base_handlers, base_handlers):
                merged_cfg = default_cfg.copy()
                merged_cfg.update(user_cfg)
                self.base_handler_cfgs.append(merged_cfg)

        if meta_handler is None:
            self.meta_handler_cfg = default_meta_handler
        else:
            merged_meta_cfg = default_meta_handler.copy()
            merged_meta_cfg.update(meta_handler)
            self.meta_handler_cfg = merged_meta_cfg

        self.base_handlers = []
        self.meta_handler = None

    def fit(self, train_data: np.array, train_label: np.array) -> None:
        """Two-stage stacking training with out-of-fold cross validation.

        Stage 1: Train base learners via K-fold CV, generate out-of-fold predictions.
        Stage 2: Train meta learner on out-of-fold predictions.
        Finally retrain all base learners on the full training set for inference.
        """
        n_samples = train_data.shape[0]
        n_base = len(self.base_handler_cfgs)

        # ---------- Stage 1: 5-fold CV for base learners ----------
        oof_predictions = np.zeros((n_samples, n_base))
        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

        for train_idx, val_idx in kf.split(train_data):
            X_train, X_val = train_data[train_idx], train_data[val_idx]
            y_train = train_label[train_idx]

            # Train each base learner on current fold
            for i, cfg in enumerate(self.base_handler_cfgs):
                handler = TASK_UTILS.build(cfg)
                handler.fit(X_train, y_train)
                # Native handler returns (N, 1) shape, flatten to (N,)
                oof_predictions[val_idx, i] = handler.predict(X_val).flatten()

        # ---------- Stage 2: Train meta learner on OOF predictions ----------
        self.meta_handler = TASK_UTILS.build(self.meta_handler_cfg)
        self.meta_handler.fit(oof_predictions, train_label)

        # ---------- Retrain base learners on full training set ----------
        self.base_handlers = []
        for cfg in self.base_handler_cfgs:
            handler = TASK_UTILS.build(cfg)
            handler.fit(train_data, train_label)
            self.base_handlers.append(handler)

    def predict(self, test_data: np.array) -> np.array:
        """Predict with stacked ensemble model.

        Args:
            test_data (numpy.array): Input architecture encoding features.

        Returns:
            numpy.array: Predicted accuracy metric, shape (N, 1).
        """
        # Collect predictions from all base learners
        base_preds = []
        for handler in self.base_handlers:
            base_preds.append(handler.predict(test_data))
        # Concatenate to shape (N, num_base)
        base_preds = np.concatenate(base_preds, axis=1)

        # Meta learner outputs final prediction
        return self.meta_handler.predict(base_preds)

    def load(self, path):
        """Load pretrained ensemble predictor (not implemented for ensemble)."""
        raise NotImplementedError(
            'Loading is not supported for StackingEnsembleHandler. '
            'Please load each handler separately.')

    def save(self, path):
        """Save ensemble predictor (not implemented for ensemble)."""
        raise NotImplementedError(
            'Saving is not supported for StackingEnsembleHandler. '
            'Please save each handler separately.')
