import os
import numpy as np
import torch
from torchvision.utils import make_grid
from tensordict import TensorDict
import matplotlib.pyplot as plt
from typing import Optional


def except_keyboard_interrupt(func):
    """ Decorator to catch `KeyboardInterrupt` and prevent stack trace from cluttering output. """

    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt:
            print("Process interrupted by user.")

    return wrapper


def get_last_update(directory: str) -> Optional[str]:
    """ Finds and returns the path to the most recently modified file in a directory. """
    assert os.path.isdir(directory), f"Directory {directory} does not exist."
    listdir: list[str] = os.listdir(directory)
    abs_listdir: list[str] = [os.path.join(directory, path) for path in listdir]
    # "os.path.isfile" left directories if an absolute path exists.
    files: list[str] = list(filter(os.path.isfile, abs_listdir))
    if len(files) == 0: return None
    # Return the newest file.
    last: str = max(files, key=os.path.getmtime)
    return last


def show_data(data: TensorDict, *keys: str) -> None:
    """ Display a grid of images from the given TensorDict for specified keys. """
    assert len(data) <= 10, "Compatibility error, only sample ≤ 10."
    grids: list[torch.Tensor] = []
    for key in keys:
        grid = make_grid(data[key], nrow=10, padding=10, normalize=True).cpu().permute(1, 2, 0).numpy()
        grids.append(grid)
    union = np.concatenate(grids, axis=0)
    plt.imshow(union)
    plt.grid(False)
    plt.show()


def mean_dict[Type](arg: dict[Type, list[int | float]]) -> dict[Type, float]:
    """ Computes the mean value for each key in a dictionary of lists. """
    return {key: (sum(sequence) / len(sequence) if len(sequence) > 0 else 0) for key, sequence in arg.items()}
