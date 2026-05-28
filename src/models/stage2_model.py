"""
efficientnet-b0 classifier for resistance value prediction with mc dropout uncertainty
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class MCDropout(nn.Dropout):
    """
    dropout that stays active during model.eval() — enables mc dropout inference

    do not call model.train() at inference time; MCDropout handles stochasticity
    """
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x, self.p, training=True, inplace=self.inplace)


class ResistorClassifier(nn.Module):
    """
    efficientnet-b0 fine-tuned for resistance value classification

    freezes stem + first 5 mbconv blocks; fine-tunes blocks 6-8 + head
    mc dropout in classifier head enables uncertainty estimation via T forward passes

    param:
        input:
            num_classes: number of discrete resistance value classes
            dropout_p: dropout probability, default 0.3
    """

    def __init__(self, num_classes: int, dropout_p: float = 0.3):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        # index 0=stem, 1-8=mbconv blocks, 9=head conv
        self.features = backbone.features
        # freeze stem (0) through block 5; unfreeze 6, 7, 8, head (9)
        for i, block in enumerate(self.features):
            requires_grad = (i >= 6)
            for p in block.parameters():
                p.requires_grad = requires_grad

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop1 = MCDropout(dropout_p)
        self.fc1 = nn.Linear(1280, 512)
        self.drop2 = MCDropout(dropout_p)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """standard forward pass → class logits"""
        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.drop1(x)
        x = F.relu(self.fc1(x))
        x = self.drop2(x)
        return self.fc2(x)

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        class_map_inv: dict,
        T: int = 20,
    ) -> dict:
        """
        run T stochastic forward passes via mc dropout → prediction + uncertainty

        mc dropout always active so model.train() is not needed here

        param:
            input:
                x: input tensor (1, 3, H, W)
                class_map_inv: {class_idx: ohms_float}
                T: number of stochastic passes
            output:
                dict: ohms, confidence, ohms_std, uncertain, top3
        """
        with torch.no_grad():
            logits = torch.stack([self(x) for _ in range(T)])   # (T, B, C)

        probs = logits.softmax(-1).mean(0)                       # (B, C) mean over passes
        top3_probs, top3_idx = probs.topk(min(3, probs.shape[-1]), dim=-1)

        predicted_idx = int(top3_idx[0, 0].item())
        predicted_ohms = class_map_inv[predicted_idx]

        # std of top-1 ohm value across T passes
        ohm_preds = [
            class_map_inv.get(int(logits[t, 0].argmax().item()), predicted_ohms)
            for t in range(T)
        ]
        ohms_std = float(torch.tensor(ohm_preds, dtype=torch.float32).std())

        return {
            'ohms': predicted_ohms,
            'confidence': float(top3_probs[0, 0]),
            'ohms_std': ohms_std,
            'uncertain': ohms_std > 0.20 * predicted_ohms,
            'top3': [
                (class_map_inv.get(int(top3_idx[0, i].item()), 0.0),
                 float(top3_probs[0, i]))
                for i in range(top3_idx.shape[1])
            ],
        }
