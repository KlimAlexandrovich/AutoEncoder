import os
import time
import csv
from collections import OrderedDict
from typing import Optional
import torch
import pandas as pd
import matplotlib.pyplot as plt
# Custom package.
from .utils import get_last_update


class SmartLogger:
    """ A utility class for logging model weights and scalar metrics during training. """

    def __init__(self, *model_names: str, log_dir: str, exp_name: str):
        """ Initialize the Logger with a directory path and experiment name. """
        self.path = os.path.join(log_dir, exp_name)
        self.checkpoint_path = os.path.join(self.path, "checkpoint")
        self.model_paths: dict[str, str] = {name: os.path.join(self.checkpoint_path, name) for name in model_names}
        self.scalars_path = os.path.join(self.path, "scalars")
        self._weights_ext = "pt"
        self.init()

    def init(self) -> None:
        """ Create the necessary directories for checkpoints and scalars. """
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.scalars_path, exist_ok=True)
        for model in self.model_paths.keys():
            os.makedirs(os.path.join(self.checkpoint_path, model), exist_ok=True)

    def checkpoint(self, weights: dict, model: str) -> None:
        """ Save model weights as a checkpoint file. """
        assert model in self.model_paths.keys(), f"Logger does not know model: {model}."
        # Ensure weights are on "CPU" before saving.
        cpu_weights = {k: v.cpu() if hasattr(v, "cpu") else v for k, v in weights.items()}
        path: str = os.path.join(self.model_paths[model], f"weights_{time.time()}.{self._weights_ext}")
        # Atomic save to avoid empty files on process interruption.
        torch.save(cpu_weights, path + ".tmp")
        os.rename(path + ".tmp", path)

    def set_scalars(self, **scalars: int | float) -> None:
        """ Log multiple scalar values with the current timestamp. """
        for name, value in scalars.items():
            self.set_scalar(time.time(), name, value)

    def set_scalar(self, dtime: float, name: str, value: int | float) -> None:
        """ Log a single scalar value to a CSV file. """
        file_path: str = os.path.join(self.scalars_path, f"{name}.csv")
        file_exists: bool = os.path.isfile(file_path)
        with open(file_path, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if not file_exists: writer.writerow(["dtime", "value"])
            writer.writerow([dtime, value])

    def get_last_update(self, model: str) -> Optional[str]:
        """ Retrieve the path to the most recent checkpoint file in the directory. """
        assert os.path.isdir(self.model_paths[model]), f"Directory {self.model_paths[model]} does not exist."
        return get_last_update(self.model_paths[model])

    def draw_scalars(self) -> None:
        """
        Plots logged metrics from CSV files.
        Automatically creates subplots for each metric found in the scalar's directory.
        """
        assert os.path.exists(self.scalars_path), f"Directory {self.scalars_path} does not exist."
        csv_files: list[str] = [file for file in os.listdir(self.scalars_path) if file.endswith(".csv")]
        if len(csv_files) == 0:
            print("No CSV files found.")
        else:
            n_files: int = len(csv_files)
            fig, axes = plt.subplots(n_files, 1, figsize=(5, 4 * n_files), sharex=False)
            axes = [axes] if (n_files == 1) else axes
            for idx, file in enumerate(csv_files):
                file_path: str = os.path.join(self.scalars_path, file)
                df: pd.DataFrame = pd.read_csv(file_path)
                metric_name: str = file.replace(".csv", "")
                # Drawing.
                axes[idx].plot(df["dtime"].index, df["value"], label=metric_name, color="dodgerblue")
                axes[idx].set_title(f"Metric: {metric_name}")
                axes[idx].set_xlabel("Epoch")
                axes[idx].set_ylabel("Value")
                axes[idx].legend()
                axes[idx].grid(True, linestyle="--", alpha=0.7)
            plt.tight_layout()
            plt.show()


class Logger:
    """ A utility class for logging model weights and scalar metrics during training. """

    def __init__(self, dir_path: str, exp_name: str):
        """ Initialize the Logger with a directory path and experiment name. """
        self.path = os.path.join(dir_path, exp_name)
        self.checkpoint_path = os.path.join(self.path, "checkpoint")
        self.scalars_path = os.path.join(self.path, "scalars")
        self._ext = "pt"
        self.init()

    def init(self):
        """ Create the necessary directories for checkpoints and scalars. """
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.scalars_path, exist_ok=True)

    def checkpoint(self, weights: OrderedDict):
        """ Save model weights as a checkpoint file. """
        torch.save(weights, os.path.join(self.checkpoint_path, f"weights_{time.time()}.{self._ext}"))

    def set_scalars(self, **scalars: int | float) -> None:
        """ Log multiple scalar values with the current timestamp. """
        for name, value in scalars.items():
            self.set_scalar(time.time(), name, value)

    def set_scalar(self, dtime: float, name: str, value: int | float) -> None:
        """ Log a single scalar value to a CSV file. """
        file_path: str = os.path.join(self.scalars_path, f"{name}.csv")
        file_exists: bool = os.path.isfile(file_path)
        with open(file_path, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if not file_exists: writer.writerow(["dtime", "value"])
            writer.writerow([dtime, value])

    def get_last_update(self) -> Optional[str]:
        """ Retrieve the path to the most recent checkpoint file in the directory. """
        assert os.path.isdir(self.checkpoint_path), f"Directory {self.checkpoint_path} does not exist."
        listdir: list[str] = os.listdir(self.checkpoint_path)
        abs_listdir: list[str] = [os.path.join(self.checkpoint_path, path) for path in listdir]
        files: list[str] = list(filter(lambda x: os.path.isfile(x) and x.endswith(self._ext), abs_listdir))
        if len(files) == 0: return None
        last: str = max(files, key=os.path.getmtime)  # Return the newest file.
        return last
