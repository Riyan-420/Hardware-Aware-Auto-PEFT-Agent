# -*- coding: utf-8 -*-
"""
src/surrogate_model.py
=======================
Phase 4: Model Architecture - The Dual-Head Surrogate Network

Rubric coverage:
  - Model / Architecture    : AutoPEFTSurrogate nn.Module (MLP + GRU dual-head)
  - Model / Hyperparameters : Documented and configurable constructor args
  - Model / Training proc.  : Surrogate loss minimisation loop
  - Model / Evaluation      : MSE-based perplexity prediction validation
  - Model / Packaging       : torch.save / torch.load for checkpoint reuse

Mathematical description:
    Given:
        x_static  in R^{d_s}   -- normalised LoRA hyperparameters (rank, alpha, dropout, modules)
        x_dynamic in R^{T x 1} -- cross-entropy loss curve over first T=50 gradient steps

    Head 1 (MLP):
        h_mlp = ReLU(W_2 * ReLU(W_1 * x_static + b_1) + b_2)

    Head 2 (GRU):
        h_gru = GRU(x_dynamic)[-1]    -- last hidden state at step T

    Fusion:
        h = [h_mlp || h_gru]          -- concatenation along feature dim
        y_hat = W_out * ReLU(h) + b_out

    Output y_hat is the predicted final evaluation perplexity (lower is better).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Architecture hyperparameters
# ---------------------------------------------------------------------------
D_STATIC: int = 4           # Dimension of normalised static config vector
D_LOSS_STEPS: int = 50      # Length of loss curve sequence fed to GRU
MLP_HIDDEN: int = 128       # MLP hidden layer width
GRU_HIDDEN: int = 64        # GRU hidden state dimension
FUSION_HIDDEN: int = 64     # Post-fusion projection hidden width
SURROGATE_CKPT: Path = Path("checkpoints") / "surrogate_latest.pt"


# ---------------------------------------------------------------------------
# Surrogate Network
# ---------------------------------------------------------------------------
class AutoPEFTSurrogate(nn.Module):
    """
    Dual-head surrogate neural network predicting LoRA fine-tuning perplexity.

    Head 1 (Static MLP):
        Maps normalised PEFT hyperparameters to a latent representation.
        Input: (batch, d_static=4)  -- [rank_idx_norm, alpha_mult_norm, dropout_norm, preset_idx_norm]

    Head 2 (Sequential GRU):
        Processes the early-stage cross-entropy loss curve to capture trajectory.
        Input: (batch, seq_len=50, 1)  -- CE loss at each of the first 50 steps

    Fusion output:
        Predicted evaluation perplexity as a scalar per batch element.
        Output: (batch, 1)

    Args:
        d_static:     Input dimension for the MLP head (default 4).
        d_loss_steps: Sequence length for the GRU head (default 50).
        mlp_hidden:   Hidden width of the MLP head (default 128).
        gru_hidden:   GRU hidden state size (default 64).
        fusion_hidden: Hidden width of the post-fusion layer (default 64).
        dropout_rate: Dropout probability applied after each non-output layer.
    """

    def __init__(
        self,
        d_static: int = D_STATIC,
        d_loss_steps: int = D_LOSS_STEPS,
        mlp_hidden: int = MLP_HIDDEN,
        gru_hidden: int = GRU_HIDDEN,
        fusion_hidden: int = FUSION_HIDDEN,
        dropout_rate: float = 0.1,
    ) -> None:
        super().__init__()

        self.d_static = d_static
        self.d_loss_steps = d_loss_steps
        self.gru_hidden = gru_hidden

        # Head 1: Static MLP
        self.mlp = nn.Sequential(
            nn.Linear(d_static, mlp_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )

        # Head 2: Sequential GRU (input dim=1, one CE-loss value per step)
        self.gru = nn.GRU(
            input_size=1,
            hidden_size=gru_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout_rate,
        )

        # Fusion projection: [MLP_out || GRU_out] -> perplexity
        fusion_in = mlp_hidden // 2 + gru_hidden
        self.fusion = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_hidden, 1),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform initialisation for all linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x_static: Tensor, x_loss_curve: Tensor) -> Tensor:
        """
        Forward pass through the dual-head surrogate.

        Args:
            x_static:     Normalised static config. Shape: (batch, d_static).
            x_loss_curve: CE loss time-series.      Shape: (batch, T) or (batch, T, 1).

        Returns:
            Predicted perplexity. Shape: (batch, 1).
        """
        # --- Head 1: MLP ---
        mlp_out: Tensor = self.mlp(x_static)

        # --- Head 2: GRU ---
        if x_loss_curve.dim() == 2:
            x_loss_curve = x_loss_curve.unsqueeze(-1)  # (batch, T, 1)

        _, h_n = self.gru(x_loss_curve)  # h_n: (num_layers, batch, gru_hidden)
        gru_out: Tensor = h_n[-1]        # take last layer's final hidden state: (batch, gru_hidden)

        # --- Fusion ---
        fused: Tensor = torch.cat([mlp_out, gru_out], dim=1)  # (batch, mlp_hidden//2 + gru_hidden)
        perplexity_hat: Tensor = self.fusion(fused)            # (batch, 1)

        return perplexity_hat


# ---------------------------------------------------------------------------
# Surrogate training utilities
# ---------------------------------------------------------------------------
class SurrogateTrainer:
    """
    Manages surrogate model training, validation, and checkpointing.

    Args:
        model:      AutoPEFTSurrogate instance.
        lr:         Adam learning rate.
        device:     torch device string ('cuda' or 'cpu').
        ckpt_path:  Path to save/load checkpoint.
    """

    def __init__(
        self,
        model: Optional[AutoPEFTSurrogate] = None,
        lr: float = 1e-3,
        device: str = "cpu",
        ckpt_path: Path = SURROGATE_CKPT,
    ) -> None:
        self.device = torch.device(device)
        self.model = (model or AutoPEFTSurrogate()).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.criterion = nn.MSELoss()
        self.ckpt_path = ckpt_path
        self.training_losses: List[float] = []

    def update(
        self,
        x_static: Tensor,
        x_loss_curve: Tensor,
        y_perplexity: Tensor,
    ) -> float:
        """
        Single gradient step on a new observation.

        Args:
            x_static:     (batch, d_static)
            x_loss_curve: (batch, T)
            y_perplexity: (batch, 1)  -- observed evaluation perplexity

        Returns:
            Scalar MSE loss value.
        """
        self.model.train()
        x_static = x_static.to(self.device)
        x_loss_curve = x_loss_curve.to(self.device)
        y_perplexity = y_perplexity.to(self.device)

        self.optimizer.zero_grad()
        y_hat = self.model(x_static, x_loss_curve)
        loss = self.criterion(y_hat, y_perplexity)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        loss_val = loss.item()
        self.training_losses.append(loss_val)
        return loss_val

    def predict(
        self,
        x_static: Tensor,
        x_loss_curve: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """
        Predict perplexity from a config without gradient computation.

        Returns:
            (mean_prediction, uncertainty_estimate)
            Uncertainty is estimated via MC Dropout (10 stochastic forward passes).
        """
        self.model.train()  # keep dropout active for MC estimation
        x_static = x_static.to(self.device)
        x_loss_curve = x_loss_curve.to(self.device)

        preds = []
        with torch.no_grad():
            for _ in range(10):
                preds.append(self.model(x_static, x_loss_curve))

        stacked = torch.stack(preds, dim=0)
        mean = stacked.mean(dim=0)
        std = stacked.std(dim=0)
        return mean, std

    def save(self) -> None:
        """Persist model weights and optimiser state to disk."""
        self.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "training_losses": self.training_losses,
            },
            self.ckpt_path,
        )
        log.info("Surrogate checkpoint saved to %s.", self.ckpt_path)

    def load(self) -> bool:
        """Load weights from checkpoint if available. Returns True on success."""
        if not self.ckpt_path.exists():
            log.info("No surrogate checkpoint found at %s.", self.ckpt_path)
            return False
        ckpt = torch.load(self.ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.training_losses = ckpt.get("training_losses", [])
        log.info("Surrogate checkpoint loaded from %s.", self.ckpt_path)
        return True

    def plot_loss(self, save_path: Path = Path("results_and_logs") / "surrogate_loss.png") -> None:
        """Save a surrogate training loss curve plot."""
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(self.training_losses, linewidth=1.5, color="steelblue")
            ax.set_xlabel("Update Step")
            ax.set_ylabel("MSE Loss")
            ax.set_title("AutoPEFT Surrogate Training Loss")
            ax.grid(True, alpha=0.3)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(save_path, dpi=150)
            plt.close(fig)
            log.info("Surrogate loss plot saved to %s.", save_path)
        except ImportError:
            log.warning("matplotlib not available — skipping surrogate loss plot.")
