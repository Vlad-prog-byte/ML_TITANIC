import torch
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from copy import deepcopy
from sklearn.utils.validation import validate_data, check_is_fitted
from typing import Any

class HardVoting(ClassifierMixin, BaseEstimator):
    def make_optim(self, optim_name: str, optim_params: dict[str, Any], model) -> None:
        self.optim_name = optim_name
        if optim_name == 'SGD':
            return torch.optim.SGD(params=model.parameters(), **optim_params)
        raise Exception('unknown optim')

    def __init__(self, models):
        super().__init__()
        self.models = models

    def fit(self, X, y):
        self.models_ = [deepcopy(model).fit(X, y) for model in self.models]
        return self

    def predict(self, X: pd.DataFrame):
        check_is_fitted(self)
        results = []
        for model in self.models_:
            results.append(np.asarray(model.predict(X), dtype=np.int64).ravel())

        hard_voting = []
        count_predictions = len(results[0])
        for i in range(count_predictions):
            count_ans = {}
            for result in results:
                count_ans[result[i]] = count_ans.get(result[i], 0) + 1
            max_key = max(count_ans, key=lambda k: count_ans[k])
            hard_voting.append(max_key)
        return hard_voting