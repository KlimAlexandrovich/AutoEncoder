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


class VCAE(AutoEncoder):
    """ Vanilla Convolutional AutoEncoder implementation. """

    def __init__(self, hidden_size: int, out_channels: int = 1, output: nn.Module = nn.Sigmoid()):
        """ Initialize encoder and decoder with specified hidden size and output activation. """
        super(VCAE, self).__init__()
        self.conv_down = nn.Sequential(
            pm.ConvBlock(64, down=True, drop=0.1),
            pm.ConvBlock(128, down=True, drop=0.1),
            pm.ConvBlock(hidden_size, down=True, final=True),
        )
        self.conv_up = nn.Sequential(
            pm.ConvBlock(hidden_size, down=False, drop=0.1),
            pm.ConvBlock(128, down=False, drop=0.1),
            pm.ConvBlock(out_channels, down=False, final=True),
        )
        self.output = output

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ Forward pass: encode input to a latent space and then decode back to reconstruction. """
        latent: torch.Tensor = self.conv_down(x)
        reconstruction = self.output(self.conv_up(latent))
        return reconstruction, latent


if __name__ == "__main__":
    configs = Configurations()
    # The logic for restarting the learning rate is not implemented,
    # so it is necessary to correct the parameters (if necessary).
    model_configs = ModelParameters(batch_size=32, hidden_size=512, lr=1e-3, min_lr=1e-6, max_grad_norm=5.)
    print(configs)
    print(model_configs)
    # Create a dataset and move it to the configured device.
    dset: TensorDictDataset = create_lfw(configs.dataset_path, configs.memmap_path)
    assert 0 <= dset["images"].min().item() < dset["images"].max().item() <= 1, "Input data is not normalized."
    # Split the dataset into training (85%) and validation (15%) sets.
    train_dset, valid_dset = random_split(dset, (0.85, 0.15))
    # If using memmap, torch can raise an exception for in-place operations for locked TensorDict.
    # To avoid this, the dataloader will unlock batches from the memmap.
    ldr_kwargs = dict(batch_size=model_configs.batch_size, collate_fn=lambda x: x.unlock_().to(model_configs.dev))
    train_ldr: DictLoader = DataLoader(train_dset, shuffle=True, **ldr_kwargs)
    valid_ldr: DictLoader = DataLoader(valid_dset, **ldr_kwargs)
    # Construct the processing pipeline including unsqueezing, resizing, augmentation, and the network itself.
    pipeline = pm.Pipeline(
        unsqueeze=TensorDictModule(lambda x: x.unsqueeze(1), in_keys="images", out_keys="transformed"),
        input_transform=TensorDictModule(
            tvt.Resize((model_configs.resize, model_configs.resize)), in_keys="transformed", out_keys="transformed"
        ),
        augment=TensorDictModule(pm.Augmentation(), in_keys="transformed", out_keys="augmented"),
        net=TensorDictModule(
            VCAE(hidden_size=model_configs.hidden_size), in_keys="augmented", out_keys=["reconstruction", "latent"]
        )
    ).to(model_configs.dev)
    reporter = SmartLogger(pipeline.__class__.__name__, log_dir=configs.logs_path, exp_name="VCAE")
    pipeline = pm.init_lazy_layers(pipeline, next(iter(valid_ldr))).apply(pm.initialize_weights)
    last_checkpoint: Optional[str] = reporter.get_last_update(pipeline.__class__.__name__)
    if last_checkpoint is not None:
        pipeline.load_state_dict(torch.load(last_checkpoint, map_location=model_configs.dev))
    optim = pm.Optimizer(
        loss_fn=pm.TensorDictMSELoss("transformed", "reconstruction"),
        optimizer=torch.optim.Adam(pipeline.parameters(), lr=model_configs.lr, weight_decay=1e-5),
        params=model_configs,
        n_epochs=2 * 10 ** 2
    )
    trainer = pm.AutoEncoderTrainer(network=pipeline, params=model_configs, optimizer=optim, logger=reporter)
    results = trainer.train(2 * 10 ** 2, train_ldr, valid_ldr)
