"""LoRA written from scratch, to understand what PEFT does. Training itself uses PEFT.

A frozen linear layer computes W x. LoRA adds a small trainable correction:

    W x  +  (alpha / r) * B A x        A: r x in_features,  B: out_features x r

For a 1536 x 1536 layer and r = 16, that is 49,152 trainable numbers instead of 2,359,296.
"""
import torch
from torch import nn


# --- Chunk 1: the layer -----------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear and adds a low-rank update."""

    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.dropout = nn.Dropout(dropout)

        for p in base.parameters():
            p.requires_grad = False
        kwargs = {"device": base.weight.device, "dtype": torch.float32}
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, **kwargs))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, **kwargs))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.scaling = alpha / r

    def forward(self, x):
        return self.base(x) + self.scaling * (self.dropout(x) @ self.lora_A.T @ self.lora_B.T)

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        self.base.weight += self.scaling * (self.lora_B @ self.lora_A)
        return self.base


# --- Chunk 2: put it into a model -------------------------------------------------------------

def inject_lora(model, target_names, r, alpha, dropout=0.0):
    """Freeze `model`, then replace every nn.Linear whose own name is in `target_names`.

    target_names: for example {"q_proj", "v_proj"}. Returns the number of layers replaced.
    """
    for p in model.parameters():
        p.requires_grad = False
    matches = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in parent.named_children()
        if name in target_names and isinstance(child, nn.Linear)
    ]
    for parent, name, child in matches:
        setattr(parent, name, LoRALinear(child, r, alpha, dropout))
    return len(matches)


def count_parameters(model):
    """Returns (trainable, total)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, sum(p.numel() for p in model.parameters())
