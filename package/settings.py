import os
from dataclasses import dataclass
import torch


@dataclass
class Configurations:
    """ Global configurations for paths. """
    dataset_path: str = os.path.join(os.path.expanduser("~"), "datasets/sklearn/lfw")
    memmap_path: str = "memmap"
    logs_path: str = "logs"


@dataclass
class ModelParameters:
    """ Hyperparameters and device settings for the model. """
    resize: int = 96
    batch_size: int = 32
    hidden_size: int = 2 ** 8
    lr: float = 1e-1
    min_lr: float = 1e-5
    max_grad_norm: float = 10.
    checkpoint_freq: int = 10
    scalars_freq: int = 1
    dev: torch.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cpu: torch.device = torch.device("cpu")
