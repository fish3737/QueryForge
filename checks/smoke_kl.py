"""CPU regression for the real actor update; requires torch, but no CUDA/FlashAttention.

Load the production methods without importing the GPU worker dependencies, then
exercise one optimizer step with a tiny categorical policy and zero advantages.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

torch.set_num_threads(1)

ROOT = Path(__file__).resolve().parents[1]


def masked_mean(values, mask):
    return (values * mask).sum() / mask.sum()


def append_to_dict(destination, values):
    for key, value in values.items():
        destination.setdefault(key, []).append(value)


def load_production_methods(legacy_sign=False):
    namespace = {"torch": torch, "DataProto": object,
                 "verl_F": SimpleNamespace(masked_mean=masked_mean),
                 "masked_mean": masked_mean, "append_to_dict": append_to_dict}
    source = ROOT / "verl/trainer/ppo/core_algos.py"
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"compute_policy_loss", "kl_penalty"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    namespace["core_algos"] = SimpleNamespace(
        compute_policy_loss=namespace["compute_policy_loss"],
        kl_penalty=namespace["kl_penalty"])
    source = ROOT / "verl/workers/actor/dp_actor.py"
    text = source.read_text()
    if legacy_sign:
        text = text.replace("policy_loss + kl_loss * self.config.kl_loss_coef",
                            "policy_loss - kl_loss * self.config.kl_loss_coef")
    tree = ast.parse(text)
    update = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "update_policy")
    exec(compile(ast.Module(body=[update], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["update_policy"]


class CpuBatch:
    """Only the batch interface needed by the production update method."""
    def __init__(self, policy, reference):
        self.meta_info = {"temperature": 1.0}
        self.batch = self
        self.values = {
            "responses": torch.arange(3).reshape(3, 1),
            "input_ids": torch.zeros(3, 2, dtype=torch.long),
            "attention_mask": torch.ones(3, 2, dtype=torch.float64),
            "old_log_probs": policy.detach().log_softmax(-1).reshape(3, 1),
            "advantages": torch.zeros(3, 1, dtype=torch.float64),
            "ref_log_prob": reference.log().reshape(3, 1),
        }

    def select(self, batch_keys):
        return self

    def split(self, size):
        return [self]

    def cuda(self):
        # Keep this numerical regression on CPU; no production CUDA calls run.
        return self

    def __getitem__(self, key):
        return self.values[key]


class TinyActor:
    def __init__(self):
        self.actor_module = torch.nn.Linear(1, 3, bias=False, dtype=torch.float64)
        self.policy = self.actor_module.weight
        with torch.no_grad():
            self.policy.copy_(torch.tensor([[1.5], [0.0], [-1.0]], dtype=torch.float64))
        self.actor_optimizer = torch.optim.SGD([self.policy], lr=0.03)
        self.config = SimpleNamespace(ppo_mini_batch_size=3, ppo_micro_batch_size=3,
                                      use_dynamic_bsz=False, use_kl_loss=True,
                                      clip_ratio=0.2, entropy_coeff=0.0,
                                      kl_loss_type="low_var_kl", kl_loss_coef=0.1)

    def _forward_micro_batch(self, micro_batch, temperature):
        log_probs = self.policy.flatten().log_softmax(-1).reshape(3, 1)
        return torch.zeros_like(log_probs), log_probs

    def _optimizer_step(self):
        norm = self.policy.grad.norm()
        self.actor_optimizer.step()
        return norm

    def divergence(self, reference):
        log_probs = self.policy.flatten().log_softmax(-1)
        return (log_probs.exp() * (log_probs - reference.log())).sum().item()


class KLDirectionChecks(unittest.TestCase):
    def test_kl_only_update_reduces_reference_divergence(self):
        reference = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        actor = TinyActor()
        before = actor.divergence(reference)
        load_production_methods()(actor, CpuBatch(actor.policy.flatten(), reference))
        self.assertLess(actor.divergence(reference), before)

    def test_fixture_detects_the_original_wrong_sign(self):
        reference = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
        actor = TinyActor()
        before = actor.divergence(reference)
        load_production_methods(legacy_sign=True)(actor, CpuBatch(actor.policy.flatten(), reference))
        self.assertGreater(actor.divergence(reference), before)

    def test_matching_reference_has_no_kl_update(self):
        actor = TinyActor()
        before = actor.policy.detach().clone()
        reference = before.flatten().softmax(-1)
        load_production_methods()(actor, CpuBatch(actor.policy.flatten(), reference))
        torch.testing.assert_close(actor.policy, before, rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
