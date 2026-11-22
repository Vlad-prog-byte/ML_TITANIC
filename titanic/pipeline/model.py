import torch.nn as nn

from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier

from catboost import CatBoostClassifier

from lightgbm import LGBMClassifier

from config import Model

from dnn import PyTorchDNN

def get_model(model: Model) -> Any:
    if model['name'] == 'CatBoostClassifier':
        return CatBoostClassifier(**model['parameters'])
    if model['name'] == 'KNeighborsClassifier':
        return  KNeighborsClassifier(**model['parameters'])
    if model['name'] == 'LogisticRegression':
        return LogisticRegression(**model['parameters'])
    if model['name'] == 'DecisionTreeClassifier':
        return DecisionTreeClassifier(**model['parameters'])
    if model['name'] == 'LGBMClassifier':
        return LGBMClassifier(**model['parameters'])
    if model['name'] == 'XGBClassifier':
        return XGBClassifier(**model['parameters'])
    if model['name'] == 'RandomForestClassifier':
        return RandomForestClassifier(**model['parameters'])
    if model['name'] == 'dnn':
        return PyTorchDNN(**model['parameters'], loss_fn=nn.BCEWithLogitsLoss(), optim_name=model['optimizer']['name'], optim_params=model['optimizer']['parameters'])

    raise Exception('Unknown model')