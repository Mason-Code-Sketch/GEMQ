"""Exercise CLI and CPU paths without importing optional HQQ or GPU operators."""
import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
import os.path as osp
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


def function(module, name, **dependencies):
    path = Path(__file__).parents[1] / "gemq" / (module + ".py")
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(argparse=argparse, torch=torch, **dependencies)
    exec(compile(ast.Module([fn], []), str(path), "exec"), ns)
    return ns[name]


@pytest.mark.parametrize("refit,skip,expected", [
    (False, False, ["evaluation"]),
    (False, True, []),
    (True, False, ["prepare_router_ft", "evaluation_gptq", "ft_routers", "evaluation_router_ft"]),
    (True, True, ["prepare_router_ft", "ft_routers"]),
])
def test_ppl_switch(refit, skip, expected):
    argv = ["quantize", "--model", "local", "--model_name", "name"]
    if refit:
        argv.append("--finetune_routers")
    if skip:
        argv.append("--skip_ppl")
    with patch.object(sys, "argv", argv):
        args = function("quantize", "parse_args")()
    calls = []

    @contextmanager
    def component(name):
        calls.append(name)
        yield

    fit, evaluate, model = Mock(), Mock(), Mock()
    run = function("quantize", "refit_and_evaluate", evaluate_perplexity=evaluate,
                   dispatch_model_to_all_devices=lambda m: m, finetune_routers=fit)
    assert run(model, None, [], args, SimpleNamespace(component=component)) is model
    assert calls == expected
    assert evaluate.call_count == (0 if skip else 1 + int(refit))
    assert fit.call_count == int(refit)
    model.eval.assert_called_once()


def test_conflicting_ppl_requests():
    with patch.object(sys, "argv", ["quantize", "--model", "x", "--model_name", "x",
                                   "--skip_ppl", "--real_quant", "--eval_real_quant"]):
        with pytest.raises(SystemExit):
            function("quantize", "parse_args")()


def test_activation_only_gradients(tmp_path):
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace()
            self.embedding = torch.nn.Embedding(12, 8)
            self.blocks = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, labels):
            return SimpleNamespace(loss=self.blocks(self.embedding(input_ids)).square().sum())

    model = Tiny()
    run = function("compute_model_stats", "compute_layer_grads", defaultdict=defaultdict,
                   get_blocks=lambda m, name: m.blocks, disable_deepseek_aux_loss=lambda *_: 0,
                   partial=partial, tqdm=lambda x, **kw: x, osp=osp, os=__import__("os"), time=time)
    samples = [(torch.arange(j, j + 4).view(1, -1), None) for j in range(2)]
    results = []
    for only in (False, True):
        args = SimpleNamespace(model_name="tiny", layer_grads_path=tmp_path / f"{only}.pt",
                               activation_grads_only=only)
        with patch.object(torch.Tensor, "cuda", lambda x: x):
            run(model, samples, args)
        results.append(torch.load(args.layer_grads_path, map_location="cpu", weights_only=False))
        assert all(p.requires_grad for p in model.parameters())
    assert all(p.grad is None for p in model.parameters())
    for i in range(2):
        assert torch.equal(results[0][i], results[1][i])
