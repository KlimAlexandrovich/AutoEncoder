import os
import sys
import warnings
from typing import Optional

warnings.filterwarnings("ignore")
if os.path.abspath("package") not in sys.path: sys.path.append(os.path.abspath("package"))

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import transforms as tvt
from tensordict.nn import TensorDictModule

from package import modules as pm
from package.data import TensorDictDataset, create_lfw
from package.logger import SmartLogger
from package.settings import Configurations, ModelParameters
from package.base_types import AutoEncoder, DictLoader


class ResConvBlock(nn.Module):
    def __init__(self, out_channels: int, down: bool = True, drop: float = 0.1, norm: nn.Module = nn.BatchNorm2d):
        super().__init__()
        if down:
            self.conv = nn.Sequential(
                nn.LazyConv2d(out_channels, kernel_size=4, stride=2, padding=1),
                norm(out_channels),
                nn.LeakyReLU(0.2),
                nn.Dropout2d(drop)
            )
            self.shortcut = nn.Sequential(
                nn.LazyConv2d(out_channels, kernel_size=1, stride=2, padding=0),
                norm(out_channels),
            )
        else:
            self.conv = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.LazyConv2d(out_channels, kernel_size=3, stride=1, padding=1),
                norm(out_channels),
                nn.LeakyReLU(0.2),
                nn.Dropout2d(drop)
            )
            self.shortcut = nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.LazyConv2d(out_channels, kernel_size=1, stride=1, padding=0),
                norm(out_channels)
            )

    def forward(self, x):
        return self.conv(x) + self.shortcut(x)


class VAE(AutoEncoder):
    def __init__(self, latent_dim: int = 128, out_channels: int = 1, output: nn.Module = nn.Sigmoid()):
        super().__init__()
        self.encoder = nn.Sequential(
            ResConvBlock(32, down=True, norm=nn.Identity),
            ResConvBlock(64, down=True, norm=nn.Identity),
            ResConvBlock(128, down=True, norm=nn.Identity),
            ResConvBlock(256, down=True, norm=nn.Identity),
            nn.Flatten()
        )
        self.fc_mu = nn.LazyLinear(latent_dim)
        self.fc_log_var = nn.LazyLinear(latent_dim)
        self.vec2matrix = nn.Sequential(
            nn.LazyLinear(256 * 6 * 6),
            nn.Unflatten(1, (256, 6, 6))
        )
        self.decoder = nn.Sequential(
            ResConvBlock(128, down=False),
            ResConvBlock(64, down=False),
            ResConvBlock(32, down=False),
            ResConvBlock(out_channels, down=False),
            output
        )

    def forward(self, x: torch.Tensor):
        latent = self.encoder(x)
        mu, log_var = self.fc_mu(latent), self.fc_log_var(latent)
        sample = pm.reparameterization(mu, log_var)
        reconstruction = self.decoder(self.vec2matrix(sample))
        return reconstruction, mu, log_var


if __name__ == "__main__":
    configs = Configurations()
    model_configs = ModelParameters(batch_size=32, hidden_size=512, lr=1e-3, min_lr=1e-5, max_grad_norm=5.)
    print(configs)
    print(model_configs)
    # ------------------------------------
    # Create a dataset and move it to the configured device.
    dset: TensorDictDataset = create_lfw(configs.dataset_path, configs.memmap_path)
    assert 0 <= dset["images"].min().item() < dset["images"].max().item() <= 1, "Input data is not normalized."
    # Verify the dimensions of the data we will be working with.
    print(f"Input data shape: {dset['images'].shape}")
    print(f"Target data shape: {dset['target'].shape}")
    # Split the dataset into training (85%) and validation (15%) sets.
    train_dset, valid_dset = random_split(dset, (0.85, 0.15))
    # If using memmap, torch can raise an exception for in-place operations for locked TensorDict.
    # To avoid this, the dataloader will unlock batches from the memmap.
    ldr_kwargs = dict(batch_size=model_configs.batch_size, collate_fn=lambda x: x.unlock_().to(model_configs.dev))
    train_ldr: DictLoader = DataLoader(train_dset, shuffle=True, **ldr_kwargs)
    valid_ldr: DictLoader = DataLoader(valid_dset, **ldr_kwargs)
    # ------------------------------------
    pipeline = pm.Pipeline(
        unsqueeze=TensorDictModule(lambda x: x.unsqueeze(1), in_keys="images", out_keys="transformed"),
        input_transform=TensorDictModule(
            tvt.Resize((model_configs.resize, model_configs.resize)), in_keys="transformed", out_keys="transformed"
        ),
        augment=TensorDictModule(pm.Augmentation(), in_keys="transformed", out_keys="augmented"),
        net=TensorDictModule(
            VAE(latent_dim=model_configs.hidden_size, output=nn.Sigmoid()),
            in_keys="augmented",
            out_keys=["reconstruction", "mu", "log_var"]
        )
    ).to(model_configs.dev)
    # ------------------------------------
    reporter = SmartLogger(pipeline.__class__.__name__, log_dir=configs.logs_path, exp_name="VAE")
    pipeline = pm.init_lazy_layers(pipeline, next(iter(valid_ldr))).apply(pm.initialize_weights)
    print(f"Parameters count: {pm.n_parameters(pipeline)}")
    # ------------------------------------
    last_checkpoint: Optional[str] = reporter.get_last_update(pipeline.__class__.__name__)
    if last_checkpoint is not None: pipeline.load_state_dict(
        torch.load(last_checkpoint, map_location=model_configs.dev))
    # ------------------------------------
    optim = pm.Optimizer(
        loss_fn=pm.VAELoss(total_steps=400 * len(train_ldr), beta_interval=(0.0, 0.2), free_bits=0.0),
        optimizer=torch.optim.Adam(pipeline.parameters(), lr=model_configs.lr, weight_decay=1e-6),
        params=model_configs,
        n_epochs=400
    )
    trainer = pm.AutoEncoderTrainer(network=pipeline, params=model_configs, optimizer=optim, logger=reporter)
    # Perform training (set epochs > 0 to start).
    results = trainer.train(400, train_ldr, valid_ldr)
