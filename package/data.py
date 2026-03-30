from typing import Any, Mapping, Optional, Self
import numpy as np
import random
import torch
from tensordict import TensorDict
from sklearn.datasets import fetch_lfw_people


class TensorDictDataset(TensorDict):
    """ A custom dataset class extending TensorDict for handling images and targets. """

    def __init__(self, images: torch.Tensor, target: torch.Tensor, batch_size: Any = None, device: Any = None):
        """ Initialize TensorDictDataset with images and target labels. """
        super().__init__(images=images, target=target, batch_size=batch_size, device=device)

    def sample(self, size: int, device: torch.device = torch.device("cpu")) -> Self:
        """ Randomly sample a subset of the dataset. """
        indexes: list[int] = random.sample(range(len(self)), size)
        return self[indexes].unlock_().to(device)


def create_lfw(path: str, memmap: Optional[str] = None) -> TensorDictDataset:
    """ Fetch the LFW dataset from sklearn and wrap it in a TensorDictDataset.
        Supports memory mapping for large datasets. """
    data: Mapping[str, Any] = fetch_lfw_people(data_home=path, resize=1)
    assert ("images" in data) and ("target" in data), "Keys 'images' and 'target' are required."
    images, target = data["images"], data["target"]
    assert isinstance(images, np.ndarray) and isinstance(target, np.ndarray), "Data should be numpy arrays."
    images, target = torch.from_numpy(images), torch.from_numpy(target)
    tensordict = TensorDictDataset(images=images, target=target, batch_size=len(images))
    return tensordict.memmap(memmap) if memmap else tensordict
