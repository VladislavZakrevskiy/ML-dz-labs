import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor


class Boosting:
    """Бинарный градиентный бустинг для меток −1 и +1."""

    def __init__(self, base_model_params=None, n_estimators=10, learning_rate=0.1,
                 subsample=0.3, early_stopping_rounds=None, plot=False,
                 base_model_class=DecisionTreeRegressor, random_state=1337):
        if not 0 < learning_rate <= 1 or not 0 < subsample <= 1:
            raise ValueError("learning_rate и subsample должны лежать в (0, 1]")
        if n_estimators < 1 or (early_stopping_rounds is not None and early_stopping_rounds < 1):
            raise ValueError("Число итераций должно быть положительным")
        self.base_model_class = base_model_class
        self.base_model_params = dict(base_model_params or {})
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.early_stopping_rounds = early_stopping_rounds
        self.plot = plot
        self.random_state = random_state

    @staticmethod
    def loss_fn(labels, logits):
        return np.logaddexp(0, -labels * logits).mean()

    def find_optimal_gamma(self, labels, logits, update):
        left, right = 0, 99

        while left < right:
            middle = (left + right) // 2
            loss = self.loss_fn(labels, logits + (middle / 99) * update)
            next_loss = self.loss_fn(labels, logits + ((middle + 1) / 99) * update)

            if loss <= next_loss:
                right = middle
            else:
                left = middle + 1

        return left / 99

    def fit_new_base_model(self, features, labels, logits):
        sample_size = max(1, int(self.subsample * len(labels)))
        indices = self.rng.choice(len(labels), size=sample_size, replace=True)
        negative_gradient = labels * expit(-labels * logits)
        model = self.base_model_class(**self.base_model_params)

        if 'random_state' in model.get_params() and model.random_state is None:
            model.set_params(random_state=int(self.rng.integers(2**31)))

        model.fit(features[indices], negative_gradient[indices])
        update = model.predict(features)
        weight = self.learning_rate * self.find_optimal_gamma(labels, logits, update)

        self.models.append(model)
        self.gammas.append(weight)

        return weight * update

    def fit(self, x_train, y_train, x_valid, y_valid):
        if not all(np.isin(labels, [-1, 1]).all() for labels in (y_train, y_valid)):
            raise ValueError("Ожидаются метки −1 и +1")

        self.rng = np.random.default_rng(self.random_state)
        self.models, self.gammas = [], []
        self.history = {"train": [], "valid": []}

        train_logits = np.zeros(len(y_train))
        valid_logits = np.zeros(len(y_valid))
        best_loss = self.loss_fn(y_valid, valid_logits)
        best_round = 0

        self.n_features_in_ = x_train.shape[1]

        for round_number in range(1, self.n_estimators + 1):
            train_logits += self.fit_new_base_model(x_train, y_train, train_logits)
            valid_logits += self.gammas[-1] * self.models[-1].predict(x_valid)
            valid_loss = self.loss_fn(y_valid, valid_logits)

            self.history["train"].append(self.loss_fn(y_train, train_logits))
            self.history["valid"].append(valid_loss)

            if valid_loss < best_loss:
                best_loss, best_round = valid_loss, round_number

            if (self.early_stopping_rounds is not None
                    and round_number - best_round >= self.early_stopping_rounds):
                break

        if self.early_stopping_rounds is not None:
            self.models = self.models[:best_round]
            self.gammas = self.gammas[:best_round]

        if self.plot:
            for split, losses in self.history.items():
                plt.plot(range(1, len(losses) + 1), losses, label=split)

            plt.xlabel("Число деревьев")
            plt.ylabel("Логистическая потеря")
            plt.legend()
            plt.show()

        return self

    def predict_proba(self, features):
        logits = np.zeros(features.shape[0])

        for weight, model in zip(self.gammas, self.models):
            logits += weight * model.predict(features)

        return np.column_stack((expit(-logits), expit(logits)))

    def score(self, features, labels):
        return roc_auc_score(labels == 1, self.predict_proba(features)[:, 1])

    @property
    def feature_importances_(self):
        importance = np.zeros(self.n_features_in_)

        for model in self.models:
            importance += model.feature_importances_

        total = importance.sum()

        return importance / total if total else importance
