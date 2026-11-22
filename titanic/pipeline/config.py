import os
import json
from typing import TypedDict, Any

class Optimizer(TypedDict):
    name: str
    parameters: dict[str, Any]

class Model(TypedDict):
    name: str
    parameters: dict[str, Any]
    pca: dict[str, Any]
    optimizer: Optimizer

class CV(TypedDict):
    name: str
    parameters: dict[str, Any]

class Search(TypedDict):
    name: str
    n_iter: int | None
    params_grid: dict[str, Any]
    file_name: str | None

class Config(TypedDict):
    model: Model
    cv: CV
    search: Search

def get_config(config_path: str) -> Config:
    if not os.path.exists(config_path):
        raise Exception(f'Path to config not found. Expected file path:{config_path}')
    with open(config_path, "r", encoding="utf-8") as file:
        config: Config = json.load(file)
    return config