from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

FIGSIZE_DOUBLE = (7.16, 5.37)
FIG_FONT = "DejaVu Serif"
FIG_FONTSIZE = 10


def _figure_style():
    plt.rcParams.update({"font.family": FIG_FONT, "font.size": FIG_FONTSIZE})


class VisualizationManager:
    @staticmethod
    def save_figure(fig, name: str, figures_dir: str):
        out = Path(figures_dir)
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.pdf", dpi=300, bbox_inches="tight")
        fig.savefig(out / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_training_curves(train_losses, val_losses, val_errors, save_path):
        _figure_style()
        fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_DOUBLE)
        epochs = range(1, len(train_losses) + 1)
        axes[0].plot(epochs, train_losses, label="Train")
        axes[0].plot(epochs, val_losses, label="Val")
        axes[0].set_title("Loss")
        axes[0].legend()
        axes[1].plot(epochs, val_errors, label="Val Loc Error", color="green")
        axes[1].set_title("Localization Error")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
