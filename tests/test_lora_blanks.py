"""Checks for the from-scratch LoRA blanks, including a comparison with PEFT."""
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402


def trained_layer(r=4, alpha=8):
    from lora_scratch import LoRALinear

    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(12, 7), r=r, alpha=alpha)
    nn.init.normal_(layer.lora_B)  # pretend it has been trained
    return layer


def test_blank_20_init():
    from lora_scratch import LoRALinear

    layer = LoRALinear(nn.Linear(12, 7), r=4, alpha=8)
    assert layer.lora_A.shape == (4, 12) and layer.lora_B.shape == (7, 4)
    assert layer.scaling == 2.0
    assert {n for n, p in layer.named_parameters() if p.requires_grad} == {"lora_A", "lora_B"}
    assert layer.lora_A.abs().sum() > 0 and layer.lora_B.abs().sum() == 0


def test_blank_21_forward():
    from lora_scratch import LoRALinear

    x, base = torch.randn(2, 5, 12), nn.Linear(12, 7)
    assert torch.equal(LoRALinear(base, r=4, alpha=8)(x), base(x)), "no change before training"
    layer = trained_layer()
    expected = layer.base(x) + 2.0 * x @ (layer.lora_B @ layer.lora_A).T
    assert torch.allclose(layer(x), expected, atol=1e-5)
    layer(x).sum().backward()
    assert layer.lora_A.grad is not None and layer.base.weight.grad is None


def test_blank_22_merge():
    layer, x = trained_layer(), torch.randn(3, 12)
    before = layer(x)
    merged = layer.merge()
    assert type(merged) is nn.Linear and torch.allclose(merged(x), before, atol=1e-5)


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.ModuleDict({"q_proj": nn.Linear(8, 8), "k_proj": nn.Linear(8, 8)})
        self.lm_head = nn.Linear(8, 3)

    def forward(self, x):
        return self.lm_head(torch.tanh(self.block["k_proj"](torch.tanh(self.block["q_proj"](x)))))


def test_blank_23_inject_lora():
    from lora_scratch import LoRALinear, count_parameters, inject_lora

    model = Toy()
    assert inject_lora(model, {"q_proj"}, r=2, alpha=4) == 1
    assert isinstance(model.block["q_proj"], LoRALinear)
    assert type(model.block["k_proj"]) is nn.Linear
    assert count_parameters(model)[0] == 2 * 8 + 8 * 2, "only the LoRA weights are trainable"


def test_blank_23_matches_peft():
    peft = pytest.importorskip("peft")
    from lora_scratch import inject_lora

    torch.manual_seed(0)
    ours, theirs = Toy(), Toy()
    theirs.load_state_dict(ours.state_dict())
    inject_lora(ours, {"q_proj", "k_proj"}, r=2, alpha=4)
    theirs = peft.get_peft_model(theirs, peft.LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "k_proj"]))
    with torch.no_grad():
        for name in ("q_proj", "k_proj"):
            a, b = ours.block[name], theirs.base_model.model.block[name]
            nn.init.normal_(a.lora_B)
            b.lora_A["default"].weight.copy_(a.lora_A)
            b.lora_B["default"].weight.copy_(a.lora_B)
    x = torch.randn(4, 8)
    assert torch.allclose(ours(x), theirs(x), atol=1e-5)
