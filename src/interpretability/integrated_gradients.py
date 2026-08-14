from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class IntegratedGradientsExtractor:
    def __init__(self, n_steps: int = 50):
        self.n_steps = n_steps

    def extract(
        self,
        model: nn.Module,
        x: torch.Tensor,
        gene_names: list[str],
        n_samples: int = 100,
    ) -> pd.DataFrame:
        from captum.attr import IntegratedGradients

        device = next(model.parameters()).device
        if len(x) > n_samples:
            idx = np.random.choice(len(x), n_samples, replace=False)
            x_sub = x[idx].to(device)
        else:
            x_sub = x.to(device)

        x_sub = x_sub.float()
        model.eval()

        def forward_func_x(inp):
            out = model(inp)
            return out[:, 0]

        def forward_func_y(inp):
            out = model(inp)
            return out[:, 1]

        ig = IntegratedGradients(forward_func_x)
        try:
            attr_x = ig.attribute(
                x_sub,
                n_steps=self.n_steps,
                internal_batch_size=8,
            )
        except Exception:
            attr_x = torch.zeros_like(x_sub)

        ig_y = IntegratedGradients(forward_func_y)
        try:
            attr_y = ig_y.attribute(
                x_sub,
                n_steps=self.n_steps,
                internal_batch_size=8,
            )
        except Exception:
            attr_y = torch.zeros_like(x_sub)

        combined = (attr_x.abs() + attr_y.abs()).mean(dim=0).cpu().numpy()

        df = pd.DataFrame({"gene": gene_names[:len(combined)], "ig_score": combined[:len(gene_names)]})
        df["rank"] = df["ig_score"].rank(ascending=False).astype(int)
        return df.sort_values("ig_score", ascending=False).reset_index(drop=True)
