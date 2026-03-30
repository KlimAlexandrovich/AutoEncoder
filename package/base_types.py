import numpy as np
import torch
from torch.utils.data import DataLoader
from tensordict import TensorDict
# Custom package.
from .data import TensorDictDataset

type Numeric = int | float | np.ndarray | torch.Tensor
type DictLoader = DataLoader[TensorDictDataset]


class AutoEncoder(torch.nn.Module):
    """ Abstract base class for all AutoEncoder architectures. """

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """ Forward pass of the autoencoder.
            Must return a tuple containing at least the reconstruction.
            Typically: (reconstruction, latent) or (reconstruction, mu, log_var). """
        pass


class LossFunction(torch.nn.Module):
    """ Abstract base class for custom loss functions compatible with TensorDict. """

    def forward(self, x: TensorDict) -> dict[str, torch.Tensor]:
        """ Calculate loss given a TensorDict containing model outputs and targets. """
        pass
