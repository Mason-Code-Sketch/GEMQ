"""Compare unrounded scales, codes and reconstructed weights with GEMQ's solver."""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from gemq.quantizers import accelerated, calibration
from gemq.quantizers.gptq import GPTQWeightQuantizer as Standard, MCMoeGPTQWeightQuantizer as MC

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
PROFILES = [(MC, True, torch.float16), (MC, False, torch.float16),
            (Standard, False, torch.float32), (Standard, True, torch.float16)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_aligned(device, profile, bits):
    cls, mixtral, dtype = profile
    torch.manual_seed(203)
    w = torch.randn(128, 256, device=device).to(torch.bfloat16)
    w[0] = 0
    w[1, :128] = 0
    w[2] *= .001
    w[3] = w[3].abs()
    q = cls(w, groupsize=128, nbits=bits, grid_dtype=dtype, mcmoe_rules=mixtral)
    q.add_batch(torch.randn(300, 256, device=device))
    expected = q.quantize()
    actual = accelerated.solve(q)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert torch.equal(q.dequantize(*actual), q.dequantize(*expected))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_grid_tile_and_tie(device, bits):
    torch.manual_seed(42)
    x = torch.randn(721, 128, device=device)
    x[0] = 0
    x[1] *= 1000
    for cls, mixtral, dtype in PROFILES:
        q = cls(x, nbits=bits, groupsize=128, grid_dtype=dtype, mcmoe_rules=mixtral)
        a = q.find_params(x, batched=True)
        b = q.find_params(x)
        assert all(torch.equal(u, v) for u, v in zip(a[:2], b[:2]))


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_fused_statistics_and_exit(device):
    class Block(nn.Module):
        def forward(self, x):
            raise AssertionError("routed computation after capture")

    block = Block()
    block.gate = lambda x: (None, None, torch.tensor([[1, 0], [0, 1], [0, 2], [2, 1]], device=device))
    block.experts = SimpleNamespace(gate_up_proj=torch.randn(4, 256, 128, device=device),
                                    act_fn=torch.nn.functional.silu)
    qs = {e: {p: Standard(torch.zeros(8, 128, device=device), groupsize=128)
              for p in ("gate_up_proj", "down_proj")} for e in range(4)}
    original = deepcopy(qs)
    batches = [torch.randn(1, 4, 128, device=device) for _ in range(3)]
    calibration.collect(block, {}, {}, block, qs, batches, {})
    for batch in batches:
        for e in range(4):
            indices = (block.gate(batch)[2] == e).nonzero(as_tuple=True)[0]
            if not indices.numel():
                continue
            x = batch[0, indices]
            original[e]["gate_up_proj"].add_batch(x)
            g, u = nn.functional.linear(x, block.experts.gate_up_proj[e]).chunk(2, -1)
            original[e]["down_proj"].add_batch(block.experts.act_fn(g) * u)
    for e in qs:
        for name, q in qs[e].items():
            assert q.nsamples == original[e][name].nsamples
            torch.testing.assert_close(q.H, original[e][name].H, rtol=0, atol=0)
    assert not block._forward_pre_hooks


@torch.no_grad()
def test_shared_input_splits_and_parallel_writeback():
    class Layer(nn.Module):
        def forward(self, x):
            self.a(x)
            self.b(x if x[0, 0] == 0 else 2*x)
            self.c(x)
    layer = Layer()
    linears = {k: nn.Linear(128, 8) for k in "abc"}
    for k, m in linears.items():
        setattr(layer, k, m)
    qs = {k: Standard(m.weight, groupsize=128, nbits=2) for k, m in linears.items()}
    originals = deepcopy(qs)
    batches = [torch.zeros(3, 128), torch.randn(4, 128), torch.zeros(5, 128)]
    calibration.collect(layer, linears, qs, None, None, batches, {})
    assert qs["a"].H is qs["c"].H
    assert qs["b"].H is not qs["a"].H
    with patch.object(accelerated, "inverse_hessian_factor", wraps=accelerated.inverse_hessian_factor) as calls:
        results = dict(accelerated.solve_groups(qs, [torch.device("cpu")] * 2))
        assert calls.call_count == 2
    for k, original in originals.items():
        for x in batches:
            original.add_batch(2*x if k == "b" else x)
        assert torch.equal(original.H, qs[k].H)
        assert all(torch.equal(a, b) for a, b in zip(original.quantize(), results[k]))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two GPUs")
def test_cuda_worker_results():
    qs = {k: MC(torch.randn(128, 256, device="cuda").half(), groupsize=128,
                nbits=k, grid_dtype=torch.float16, mcmoe_rules=True) for k in (1, 2, 3, 4)}
    for q in qs.values():
        q.add_batch(torch.randn(320, 256, device="cuda"))
    results = dict(accelerated.solve_groups(qs, [torch.device("cuda", i) for i in (0, 1)]))
    for k, q in qs.items():
        assert all(torch.equal(a, b) for a, b in zip(q.quantize(), results[k]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kind", ["mixtral", "qwen3", "deepseek"])
@torch.no_grad()
def test_tiny_decoder_writeback(kind, tmp_path):
    import pickle
    from transformers import AutoModelForCausalLM, MixtralConfig, Qwen3MoeConfig, DeepseekV2Config
    from gemq.quantize import quantize_weights_gptq

    torch.manual_seed(14)
    common = dict(vocab_size=64, hidden_size=128, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=4, num_experts_per_tok=2,
                  max_position_embeddings=64, use_cache=False)
    if kind == "mixtral":
        name = "mistralai/Mixtral-8x7B-v0.1"
        config = MixtralConfig(**common, num_local_experts=4)
    elif kind == "qwen3":
        name = "Qwen/Qwen3-30B-A3B"
        config = Qwen3MoeConfig(**common, moe_intermediate_size=128, num_experts=4, head_dim=32)
    else:
        name = "deepseek-ai/DeepSeek-V2-Lite"
        config = DeepseekV2Config(**common, n_routed_experts=4, n_shared_experts=1,
            moe_intermediate_size=128, first_k_dense_replace=1, q_lora_rank=None,
            kv_lora_rank=128, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32)
    base = AutoModelForCausalLM.from_config(config, attn_implementation="eager",
                                           experts_implementation="eager").half().eval()
    path = tmp_path / "plan.pkl"
    with path.open("wb") as file:
        pickle.dump([{0: 1, 1: 2, 2: 3, 3: 1} for _ in range(2)], file)
    args = SimpleNamespace(model_name=name, mixed=kind != "deepseek", bit_cfg=str(path),
        expert_wbits=2, attn_wbits=4, gate_wbits=16, dense_wbits=4, groupsize=128,
        blocksize=128, percdamp=.01, actorder=False, static_groups=False, mse=True,
        reproduce_mcmoe=kind != "qwen3", nsamples=3, verbose=False, real_quant=True)
    data = [(torch.randint(0, 64, (1, 16), device="cuda"), None) for _ in range(3)]
    def run(fast):
        args.fast_gptq = fast
        model = deepcopy(base)
        modules, packed = quantize_weights_gptq(model, data, args)
        if kind != "deepseek":
            assert len(packed) == 2 and all(len(experts) == 4 for experts in packed.values())
        state = dict(model.state_dict())
        state.update({(k, "codes"): m.gemq_packed_codes for k, m in modules.items()})
        for l, experts in packed.items():
            for e, projections in experts.items():
                for p, fields in projections.items():
                    for key, value in fields.items():
                        if torch.is_tensor(value):
                            state[l, e, p, key] = value
        state["logits"] = model.cuda()(data[0][0], use_cache=False).logits.cpu()
        return state

    expected, actual = run(False), run(True)
    assert expected.keys() == actual.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0, msg=str(key))

@pytest.mark.parametrize("groupsize", [64, 128])
def test_group_sizes_and_no_mse(groupsize):
    torch.manual_seed(12)
    q = MC(torch.randn(8, 256), groupsize=groupsize, nbits=2, mse=False,
           grid_dtype=torch.float16, mcmoe_rules=True)
    q.add_batch(torch.randn(300, 256))
    expected = deepcopy(q).quantize()
    actual = dict(accelerated.solve_groups({"w": q}, [torch.device("cpu")]))["w"]
    assert all(torch.equal(u, v) for u, v in zip(actual, expected))


@pytest.mark.parametrize("fused,count", [(True, 8), (False, 64)])
def test_complete_expert_placement(fused, count):
    """Exercise the real scheduler with lightweight stand-ins for large matrices."""
    def quantizer(h):
        return SimpleNamespace(H=h, percdamp=.01, blocksize=128, groupsize=128,
                               columns=128, nbits=2, grid_dtype=torch.float16)

    def placement(job, device, *, parallel):
        return [(key, device.index) for group in job for key, _ in group]

    qs = {}
    if not fused:
        qs["self_attn.o_proj"] = quantizer(object())
    experts = []
    for e in range(count):
        if fused:
            keys = [(e, "gate_up_proj"), (e, "down_proj")]
        else:
            keys = [f"mlp.experts.{e}.{proj}_proj" for proj in ("gate", "up", "down")]
        experts.append(keys)
        h = object()
        for key in keys[:-1]:
            qs[key] = quantizer(h)
        qs[keys[-1]] = quantizer(object())
    with patch.object(accelerated, "_worker", placement):
        rows = list(accelerated.solve_groups(qs, [torch.device("cpu", i) for i in (0, 1)]))
    by_key = dict(rows)
    assert len(rows) == len(qs) and by_key.keys() == qs.keys()
    assignments = [{by_key[k] for k in keys} for keys in experts]
    assert assignments.count({0}) == assignments.count({1}) == count // 2


@pytest.mark.parametrize("fused", [False, True])
@torch.no_grad()
def test_complete_experts_preserve_codes_and_grids(fused):
    torch.manual_seed(37)
    qs = {}
    for e, bits in enumerate((1, 2, 3)):
        h = torch.randn(160, 128)
        for name in (("gate_up_proj", "down_proj") if fused else ("gate_proj", "up_proj", "down_proj")):
            key = (e, name) if fused else f"mlp.experts.{e}.{name}"
            q = MC(torch.randn(8, 128), nbits=bits, groupsize=128,
                   grid_dtype=torch.float16, mcmoe_rules=fused)
            if name == "up_proj":
                q.H = qs[f"mlp.experts.{e}.gate_proj"].H
            else:
                q.add_batch(h if name != "down_proj" else torch.randn_like(h))
            qs[key] = q
    expected = dict(accelerated.solve_groups(qs, [torch.device("cpu")]))
    with patch.object(accelerated, "inverse_hessian_factor", wraps=accelerated.inverse_hessian_factor) as factors:
        actual = dict(accelerated.solve_groups(qs, [torch.device("cpu")] * 2))
    assert factors.call_count == 6
    assert actual.keys() == expected.keys()
    for key, result in actual.items():
        assert all(torch.equal(x, y) for x, y in zip(result, expected[key], strict=True))
        assert torch.equal(qs[key].dequantize(*result), qs[key].dequantize(*expected[key]))
