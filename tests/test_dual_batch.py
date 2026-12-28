"""CPU and optional dual-CUDA checks of expert partitioning and window counts."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gemq.quantizers import calibration
from gemq.quantizers.gptq import MCMoeGPTQWeightQuantizer as Quantizer


class Gate(nn.Module):
    def forward(self, x):
        return (x[..., 0].long().reshape(-1, 1), None, None)


class Sparse(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = Gate()
        self.experts = nn.ModuleList(nn.Linear(8, 8, bias=False) for _ in range(3))

    def forward(self, x):
        ids = self.gate(x)[0].flatten()
        for i, expert in enumerate(self.experts):
            rows = x.flatten(0, 1)[ids == i]
            if rows.numel():
                expert(rows)


@torch.no_grad()
@pytest.mark.parametrize("fused", [False, True])
def test_gptq_counts_only_windows_using_each_expert(fused):
    torch.manual_seed(7)
    x = torch.randn(4, 4, 8)
    x[:, :, 0] = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1]])
    block = Sparse()
    if fused:
        block = nn.Module()
        block.gate = lambda x: (None, None, Gate()(x)[0])
        block.experts = SimpleNamespace(gate_up_proj=torch.randn(3, 16, 8),
                                        act_fn=torch.nn.functional.silu)
        block.forward = lambda x: pytest.fail("expected early exit")

    def collect(batch):
        make = lambda: Quantizer(torch.zeros(8, 8), groupsize=8)
        if fused:
            qs = {i: {name: make() for name in ("gate_up_proj", "down_proj")} for i in range(3)}
            calibration.collect(block, {}, {}, block, qs, x.split(batch), {})
            return [q for row in qs.values() for q in row.values()]
        linears = {f"mlp.experts.{i}.gate_proj": m for i, m in enumerate(block.experts)}
        qs = {k: make() for k in linears}
        calibration.collect(block, linears, qs, block if batch > 1 else None, None, x.split(batch), {})
        return list(qs.values())

    reference = collect(1)
    for batch in (2, 4):
        for before, after in zip(reference, collect(batch), strict=True):
            assert before.nsamples == after.nsamples
            torch.testing.assert_close(before.H, after.H, rtol=2e-5, atol=2e-5)


class Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(8, 8, bias=False)
        self.up_proj = nn.Linear(8, 8, bias=False)
        self.down_proj = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.down_proj(self.gate_proj(x) * self.up_proj(x))


class DeepBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([Expert(), Expert()])
        self.shared_experts = Expert()

    def forward(self, x):
        return self.shared_experts(x) + sum(m(x) for m in self.experts)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("cuda", [False, pytest.param(True, marks=pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="needs two GPUs"))])
@torch.no_grad()
def test_parallel_scores_match_serial_and_restore_weights(fused, cuda):
    from gemq.compute_model_stats import _score_block
    from gemq.utils.model_utils import get_moe_block
    torch.manual_seed(3)
    devices = [torch.device("cuda", i) if cuda else torch.device("cpu") for i in range(2)]
    if fused:
        from transformers import MixtralConfig, MixtralForCausalLM
        cfg = MixtralConfig(vocab_size=8, hidden_size=16, intermediate_size=16,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                            num_local_experts=3, num_experts_per_tok=2)
        name = "mistralai/Mixtral-8x7B-v0.1"
        block = get_moe_block(MixtralForCausalLM(cfg).model.layers[0], name)
    else:
        block = DeepBlock()
        name = "deepseek-ai/DeepSeek-V2-Lite"
    block.to(devices[0]).eval()
    initial = deepcopy(block.state_dict())
    x = torch.randn(4, 4, 16 if fused else 8, device=devices[0])
    y = block(x)
    args = (block, x, y, torch.rand_like(x).double(), [1, 2, 3], 2)
    serial = _score_block(*args, model_name=name, mcmoe_rules=fused)
    parallel = _score_block(*args, model_name=name, mcmoe_rules=fused, devices=devices)
    assert list(serial) == list(parallel) == [0, 1, 2]
    for e in serial:
        assert parallel[e] == pytest.approx(serial[e])
        assert max(parallel[e].values()) > 0
    assert all(torch.equal(v, initial[k]) for k, v in block.state_dict().items())


@torch.no_grad()
def test_batched_gptq_propagates_quantized_activations():
    from transformers import MixtralConfig, MixtralForCausalLM
    from gemq.quantize import _quantize_layers

    torch.manual_seed(12)
    cfg = MixtralConfig(vocab_size=32, hidden_size=128, intermediate_size=128,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                        num_local_experts=2, num_experts_per_tok=2, use_cache=False)
    cfg._attn_implementation = "eager"
    model = MixtralForCausalLM(cfg).eval()
    ids = torch.randint(0, 32, (4, 8))
    args = SimpleNamespace(model_name="mistralai/Mixtral-8x7B-v0.1", mixed=False,
                           groupsize=128, blocksize=128, percdamp=.01, expert_wbits=2,
                           attn_wbits=4, gate_wbits=16, dense_wbits=4, verbose=False,
                           mse=True, reproduce_mcmoe=True, actorder=False, static_groups=False,
                           gptq_batch_size=2, nsamples=4, real_quant=False)
    seen = []
    def record(layer, inputs):
        seen.append(inputs[0].clone())
    handle = model.model.layers[1].register_forward_pre_hook(record)
    _quantize_layers(model, [(x, None) for x in ids.split(1)], args, [torch.device("cpu")] * 2)
    assert [len(x) for x in seen] == [2, 2]
    logits = model(ids).logits
    handle.remove()
    assert torch.isfinite(logits).all()
    torch.testing.assert_close(torch.cat(seen[:2]), seen[2], rtol=2e-4, atol=2e-5)
