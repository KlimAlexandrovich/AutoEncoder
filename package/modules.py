import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_, get_total_norm
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms as tvt
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
from collections import OrderedDict, defaultdict
from typing import Optional, Callable, Self, Generator
from tqdm import tqdm
# Custom package.
from .logger import SmartLogger
from .base_types import LossFunction, DictLoader, Numeric
from .settings import ModelParameters
from .data import TensorDictDataset
from .utils import except_keyboard_interrupt, mean_dict


class Augmentation(nn.Module):
    """ Image augmentation module. Applied only during the training cycle. """

    def __init__(self):
        """ Initialize geometric and photometric transformations. """
        super(Augmentation, self).__init__()
        self.geometry = tvt.Compose([
            tvt.RandomHorizontalFlip(p=0.5),
        ])
        self.photometry = tvt.Compose([
            tvt.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            tvt.RandomApply([tvt.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.2),
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ Apply augmentations if the module is in training mode. """
        return self.photometry(self.geometry(x)) if self.training else x


class FullyConnectedBlock(nn.Sequential):
    """ A building block for fully connected networks with Linear, BatchNorm, ReLU, and Dropout layers. """

    def __init__(self, out_features: int, final: bool = False, drop: float = 0.2):
        """ Initialize the block. 'final' flag removes normalization, activation, and dropout. """
        super(FullyConnectedBlock, self).__init__(
            nn.LazyLinear(out_features),
            nn.BatchNorm1d(out_features) if not final else nn.Identity(),
            nn.ReLU() if not final else nn.Identity(),
            nn.Dropout(drop) if not final else nn.Identity()
        )


class ConvBlock(nn.Sequential):
    """ A building block for convolutional networks with Conv2d, BatchNorm, LeakyReLU, and Dropout layers. """

    def __init__(self, out_channels: int, down: bool = True, final: bool = False, drop: float = 0.2):
        """ Initialize the block. Supports downsampling (strided convolution)
            and upsampling (bilinear interpolation and convolution).
            'final' flag removes normalization, activation, and dropout. """
        # Using a combination of "Upsample" and "Conv2d"
        # for minimizing artifacts in generated images
        # discussed in the following work:
        # "HingeRLC-GAN: Combating Mode Collapse with Hinge Loss
        # and RLC Regularization" (https://arxiv.org/abs/2503.19074)
        resizing: nn.Module = nn.LazyConv2d(out_channels, 3, 2, 1) if down else nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear"),
            nn.LazyConv2d(out_channels, 3, 1, 1)
        )
        super(ConvBlock, self).__init__(
            resizing,
            nn.BatchNorm2d(out_channels) if not final else nn.Identity(),
            nn.LeakyReLU() if not final else nn.Identity(),
            nn.Dropout2d(drop) if not final else nn.Identity()
        )


class Pipeline(TensorDictSequential):
    """ Sequential pipeline for processing TensorDicts through multiple modules. """

    def __init__(self, **modules: TensorDictModule) -> None:
        """ Initialize the pipeline with named TensorDictModules. """
        super().__init__(OrderedDict([(name, module) for name, module in modules.items()]))


class TensorDictMSELoss(LossFunction):
    """ MSE Loss implementation for TensorDicts. """

    def __init__(self, input_key: str, target_key: str, reduction: str = "mean"):
        """ Initialize loss with specific keys for input and target. """
        super().__init__()
        self.input_key = input_key
        self.target_key = target_key
        self.loss_fn = nn.MSELoss(reduction=reduction)

    def forward(self, td: TensorDict) -> dict[str, torch.Tensor]:
        """ Calculate MSE loss between tensors identified by keys in the TensorDict. """
        return dict(loss=self.loss_fn(td[self.input_key], td[self.target_key]))


class VAELoss(LossFunction):
    """ Loss function for Variational AutoEncoder, combining reconstruction loss and KL divergence. """

    def __init__(
            self,
            total_steps: int,
            beta_interval: tuple[float, float],
            base_loss: Optional[nn.Module] = None,
            free_bits: float = 0.0
    ):
        """ Initialize VAE loss with beta scheduling for KL-divergence. """
        super().__init__()
        self.reconstruction_loss = nn.BCEWithLogitsLoss(reduction="mean") if (base_loss is None) else base_loss
        self.free_bits = free_bits
        self._beta_start, self._beta_stop = beta_interval
        self._total_steps, self._curr_step = total_steps, 0
        self._keys = ["transformed", "reconstruction", "mu", "log_var"]

    @property
    def beta(self) -> float:
        """ Current beta value for KL divergence weighting. """
        return linear_decay(self._beta_start, self._beta_stop, self._curr_step, self._total_steps)

    def forward(self, output: TensorDict) -> dict[str, torch.Tensor]:
        """ Calculate the total VAE loss. """
        assert all(map(lambda x: x in output.keys(), self._keys)), f"{self._keys} is not in {output.keys()}."
        src, output, mu, log_var = output["transformed"], output["reconstruction"], output["mu"], output["log_var"]
        log_var = torch.clamp(log_var, -10, 10)  # Avoid numerical instability.
        log_likelihood = self.reconstruction_loss(output, src)
        kl_divergence = torch.mean(-0.5 * (1 + log_var - mu.pow(2) - log_var.exp()))
        # Мы штрафуем только за ту часть KL, которая превышает порог.
        # Если kl_divergence < free_bits, то значение будет 0.
        kl_loss = torch.clamp(kl_divergence - self.free_bits, min=0.0)
        self._curr_step += 1
        return dict(
            # Используем kl_loss для градиентов, но логируем чистую kl_divergence
            loss=log_likelihood + self.beta * kl_loss,
            log_likelihood=log_likelihood,
            beta=self.beta,
            kl_divergence=kl_divergence
        )


class Optimizer:
    """ Manages the optimization process,
        including loss calculation, gradient clipping,
        and learning rate scheduling. """

    def __init__(
            self,
            loss_fn: LossFunction,
            optimizer: torch.optim.Optimizer,
            params: ModelParameters,
            n_epochs: int = 10 ** 2
    ):
        self.loss_fn: LossFunction = loss_fn
        self.optimizer = optimizer
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=n_epochs, eta_min=params.min_lr)
        self.clipping = params.max_grad_norm
        self.__epoch: int = 0

    def zero_grad(self) -> None:
        """ Resets gradients. """
        self.optimizer.zero_grad()

    def parameters(self) -> Generator[torch.Tensor]:
        """ Retrieves parameters from optimizer's param_groups. """
        return (param for group in self.optimizer.param_groups for param in group.get("params"))

    def step(self, loss: torch.Tensor, epoch: int) -> dict[str, float]:
        """ Performs an optimization step with gradient clipping. """
        self.zero_grad()
        loss.backward()
        grad_norm: float = clip_grad_norm_(self.parameters(), self.clipping).item()
        weights_norm: float = get_total_norm(self.parameters()).item()
        self.optimizer.step()
        if self.__epoch != epoch:
            # Perform a scheduler step once at an epoch.
            self.__epoch = epoch
            self.scheduler.step()
        last_lr: float = float(self.scheduler.get_last_lr()[0])
        return dict(grad_norm=grad_norm, weights_norm=weights_norm, lr=last_lr)


class AutoEncoderTrainer:
    """ Standard trainer for AutoEncoder models. """

    def __init__(
            self, network: TensorDictSequential, params: ModelParameters, optimizer: Optimizer, logger: SmartLogger
    ):
        """ Initialize the trainer with network, parameters, optimizer, and logger. """
        self.network = network
        self.params = params
        self.optimizer = optimizer
        self.logger = logger
        self._epoch: int = 0

    def step(self, batch: TensorDict, train: bool) -> dict[str, float | torch.Tensor]:
        """ Evaluate a batch in training or validation mode. Returns loss tensor and optional metrics dict. """
        context_manager = torch.enable_grad if train else torch.no_grad
        with context_manager():
            output: TensorDict = self.network(batch)
            loss: dict[str, torch.Tensor] = self.optimizer.loss_fn(output)
        metrics: dict[str, float] = self.optimizer.step(loss["loss"], self._epoch) if train else dict()
        overlap: set[str] = set(loss.keys()) & set(metrics.keys())
        assert overlap == set(), f"Loss and metrics keys overlap: {overlap}"
        return metrics | loss

    def perform_hooks(self, metrics: dict[str, float]):
        """ Perform logging and checkpointing hooks. """
        if self._epoch % self.params.checkpoint_freq == 0:
            self.logger.checkpoint(self.network.state_dict(), self.network.__class__.__name__)
        if self._epoch % self.params.scalars_freq == 0:
            self.logger.set_scalars(**metrics)

    @except_keyboard_interrupt
    def train(
            self, epochs: int, train_data: DictLoader, valid_data: DictLoader, hook: Optional[Callable] = None
    ) -> Self:
        """ Main training loop with per-epoch averaged logging. """
        progress_bar = tqdm(range(0, epochs), total=epochs, desc="First iteration...")
        for epoch in progress_bar:
            self._epoch = epoch
            metrics: defaultdict[str, list[float]] = defaultdict(list)
            # Training phase ------------------------
            self.network.train()
            for batch in train_data:
                info: dict[str, float | torch.Tensor] = self.step(batch, train=True)
                info: dict[str, float] = {f"train_{key}": float(value) for key, value in info.items()}
                for key, value in info.items(): metrics[key].append(value)
            # Validation phase ----------------------
            self.network.eval()
            for batch in valid_data:
                info: dict[str, float | torch.Tensor] = self.step(batch, train=False)
                info: dict[str, float] = {f"valid_{key}": float(value) for key, value in info.items()}
                for key, value in info.items(): metrics[key].append(value)
            # Perform hooks -------------------------
            averaged_metrics: dict[str, float] = mean_dict(metrics)
            self.perform_hooks(averaged_metrics)
            # Show progress
            progress_bar.set_postfix({key: f"{value:.5f}" for key, value in averaged_metrics.items()})
            if hook is not None: hook()
        return self


def reparameterization(mu: Numeric, log_var: Numeric) -> Numeric:
    """ Reparameterization trick to sample from N(mu, var) while allowing backpropagation. """
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)
    return mu + std * eps


def linear_decay(init_val: float, final_val: float, cur_step: int, total_steps: int) -> float:
    """ Calculate the linearly decayed value based on the current step and total steps. """
    if cur_step >= total_steps: return final_val
    return (init_val * (total_steps - cur_step) + final_val * cur_step) / total_steps


def init_lazy_layers(network: nn.Module, data: TensorDictDataset) -> nn.Module:
    """ Perform a dummy forward pass to initialize PyTorch Lazy layers. """
    _ = network(data)
    return network


def initialize_weights(module: nn.Module) -> None:
    """
    Initializes weights for different types of neural network modules.
    Uses Kaiming initialization for Convolutional layers and Xavier initialization for Linear
    and Transformer layers.

    Args:
        module: The neural network module to initialize.
    """
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.bias, 0)
        nn.init.constant_(module.weight, 1.0)
    elif isinstance(module, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
        for param in module.parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
    elif isinstance(module, nn.LSTM):
        for name, param in module.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.constant_(param.data, 0)
                n = param.size(0)
                param.data[n // 4:n // 2].fill_(1.0)


def n_parameters(module: nn.Module) -> int:
    """ Calculate the total number of trainable parameters in a module. """
    total: int = 0
    for param in module.parameters(): total += np.prod(list(param.shape))
    return total
