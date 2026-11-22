import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import validate_data, check_is_fitted
from typing import Any

class PyTorchDNN(ClassifierMixin, BaseEstimator):
    def make_optim(self, optim_name: str, optim_params: dict[str, Any], model) -> None:
        self.optim_name = optim_name
        if optim_name == 'SGD':
            return torch.optim.SGD(params=model.parameters(), **optim_params)
        raise Exception('unknown optim')

    def __init__(self,
            seed: int,
            epochs: int,
            loss_fn: nn.BCEWithLogitsLoss,
            optim_name: str,
            optim_params: dict[str, Any],
            hidden_layers: list[dict[str, Any]]
        ):
        super().__init__()
        self.seed = seed
        self.epochs = epochs
        self.optim_name = optim_name
        self.optim_params = optim_params
        self.loss_fn = loss_fn
        self.hidden_layers = hidden_layers

    def create_function_activation(self, hidden_layer: dict[str, Any]):
        if hidden_layer.get('activation_name') is None:
            return nn.ReLU()
        if hidden_layer['activation_name'] == 'Relu':
            return nn.ReLU()
        if hidden_layer['activation_name'] == 'Sigmoid':
            return nn.Sigmoid()
        if hidden_layer['activation_name'] == 'LeakyReLU':
            return nn.LeakyReLU(**hidden_layer.get("activation_params", {}))
        if hidden_layer['activation_name'] == 'Tanh':
            return nn.Tanh(**hidden_layer.get("activation_params", {}))
        if hidden_layer['activation_name'] == 'Softmax':
            return nn.Softmax(**hidden_layer.get("activation_params", {}))
        raise Exception('Unknown function activation')

    def create_model(self, X: pd.DataFrame) -> nn.Sequential:
        layers = []
        in_features = X.shape[1]
        for hidden_layer in self.hidden_layers:
            units = hidden_layer['units']
            layers.append(nn.Linear(in_features, out_features=units))
            if hidden_layer.get('batch_norm', False):
                layers.append(nn.BatchNorm1d(num_features=units))

            layers.append(self.create_function_activation(hidden_layer))

            if hidden_layer.get("dropout", 0) > 0:
                layers.append(nn.Dropout(hidden_layer["dropout"]))
            in_features = units

        layers.append(nn.Linear(in_features, 1))
        return nn.Sequential(*layers)

    def fit(self, X: pd.DataFrame, y: pd.DataFrame):
        X, y = validate_data(self, X, y)

        torch.manual_seed(self.seed)
        self.model_ = self.create_model(X)

        X_train_dnn = torch.as_tensor(X, dtype=torch.float32)
        y_train_dnn = torch.as_tensor(y, dtype=torch.float32)

        generator=torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(
            dataset=TensorDataset(X_train_dnn, y_train_dnn),
            shuffle=True,
            batch_size=70,
            generator=generator
        )

        self.optim_ = self.make_optim(self.optim_name, self.optim_params, self.model_)

        self.model_.train()
        for _ in range(self.epochs):
            for batch_data, batch_targets in train_loader:
                #compute prediction
                y_pred = self.model_(batch_data).flatten()
                #compute loss
                loss = self.loss_fn(y_pred, batch_targets.float())
                #update parameters
                loss.backward()
                self.optim_.step()
                self.optim_.zero_grad()
        return self

    def predict(self, X: pd.DataFrame):
        check_is_fitted(self)
        X = validate_data(self, X, reset=False)
        self.model_.eval()
        with torch.no_grad():
            X_train_dnn = torch.as_tensor(X, dtype=torch.float32)
            y_pred = self.model_(X_train_dnn).flatten()
            return (y_pred >= 0).long().cpu().numpy()