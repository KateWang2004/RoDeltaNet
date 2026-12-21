"""Independent checks of both recurrences and end-to-end checkpoint recovery."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import torch
from torch.nn.functional import normalize

import train
from rodeltanet import key, full
from rodeltanet.recipe import VARIANTS, recipe
from rodeltanet.helpers import lr_multiplier
from rodeltanet.model import build_model, set_precision_policy
from rodeltanet.recipe import SyntheticWindows
from rodeltanet.r_monitor import probe
from rodeltanet.precision_metrics import precision_dtype_probes


def sequential(k, q, v, g, beta, eta, key_only):
    """Explicit token recurrence with a frozen block-entry reference for each chunk."""
    width = k.shape[-1]
    eye = torch.eye(width)
    state = k.new_zeros(*k.shape[:2], width, v.shape[-1])
    reference = predictor = torch.zeros_like(state)
    ys = []
    for pos in range(k.size(2)):
        if pos % 64 == 0:
            reference = predictor
            if key_only:
                predictor = torch.zeros_like(state)
        x, query, value = (a[:, :, pos] for a in (k, q, v))
        alpha = g[:, :, pos].exp()[..., None, None]
        gate = beta[:, :, pos, None, None]
        x, query, value = x.unsqueeze(-2), query.unsqueeze(-2), value.unsqueeze(-2)
        z = (value - alpha * (x @ reference)) @ reference.mT
        predictor = alpha * predictor
        predictor = predictor + gate * x.mT @ (value - x @ predictor)
        if key_only:
            state = alpha * state
            state = state + gate * (x + eta * z).mT @ (value - x @ state)
        else:
            scale = x.norm(dim=-1) * z.norm(dim=-1) + (x * z).sum(-1).abs()
            z = z / scale.clamp_min(1e-12)[..., None]
            # At the configured eta the normalized transform stays inside [-1, 2].
            transform = eye + eta * alpha * (x.mT @ z + z.mT @ x)
            x, query = x @ transform, query @ transform
            state = alpha * (transform @ state)
            state = state + gate * x.mT @ (value - x @ state)
        ys.append(query @ state)
    return torch.cat(ys, dim=-2)


class PretrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        os.environ["KVCACHE_TRIANGULAR_BACKEND"] = "native"

    def test_chunk_scan_and_gradients(self):
        torch.manual_seed(77)
        shape = (1, 2, 192, 8)
        inputs = [
            normalize(torch.randn(shape), dim=-1),
            torch.randn(shape),
            torch.randn(shape),
            -torch.rand(shape[:-1]) * 0.015,
            torch.rand(shape[:-1]) * 0.6,
        ]
        for x in inputs:
            x.requires_grad_()
        weight = torch.randn(shape)
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                eta = recipe(variant)[0]["eta"]
                only_key = variant == "rodeltanet-key"
                scan = key.scan if only_key else full.scan
                result = scan(*inputs, eta=eta)[0]
                expected = sequential(*inputs, eta=eta, key_only=only_key)
                torch.testing.assert_close(result, expected, rtol=2e-4, atol=2e-5)
                gradients = torch.autograd.grad(result, inputs, weight)
                reference = torch.autograd.grad(expected, inputs, weight)
                for actual, target in zip(gradients, reference):
                    torch.testing.assert_close(actual, target, rtol=4e-4, atol=5e-5)

    def test_schedule_and_recipe(self):
        for variant in VARIANTS:
            spec, arch = recipe(variant)
            batch = spec["microbatch"] * spec["world_size"] * spec["gradient_accumulation"]
            self.assertEqual(batch, 256)
            self.assertEqual(arch["chunk_size"], 64)
            self.assertEqual(28672 * batch * 2048, 15032385536)
            self.assertEqual(lr_multiplier(0), 1 / 1024)
            self.assertEqual(lr_multiplier(1024), 1)
            self.assertGreater(lr_multiplier(29999), 0.1)

    def test_probes(self):
        device = torch.device("cpu")
        data = SyntheticWindows()
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                spec, arch = recipe(variant, True)
                model = build_model(dict(arch, eta=spec["eta"]), variant)
                set_precision_policy(model, spec["precision_policy"])
                if variant == "rodeltanet-key":
                    self.assertGreater(key.direction_probe(model, data, [0, 1], device), 0)
                else:
                    settings = dict(
                        spec["r_monitor"],
                        rule=spec["r_rule"],
                        parameter=spec["eta"],
                        clip_upper=spec["clip_upper"],
                    )
                    stats, _ = probe(model, data.ids[:2], [0, 1], settings, device, True)
                    self.assertTrue(stats["transparency_checked"])
                    self.assertGreater(stats["reconstruction_checks"], 0)
                self.assertTrue(model.training)
                handles, observed, expected = precision_dtype_probes(
                    model, spec["precision_policy"]
                )
                try:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        model(torch.as_tensor(data.ids[:1].astype("int64")))
                    self.assertEqual(observed, expected)
                finally:
                    for handle in handles:
                        handle.remove()

    def test_resume(self):
        for variant in VARIANTS:
            with self.subTest(variant=variant), TemporaryDirectory() as tmp:
                root = Path(tmp)

                def run(name, *extra):
                    train.main(
                        ["--smoke", "--variant", variant, "--run-dir", str(root / name), *extra]
                    )

                run("continuous")
                run("split", "--stop-at", "1")
                run("split", "--resume")

                def read(name):
                    folder = root / name
                    commit = json.loads((folder / "latest.json").read_bytes())
                    self.assertEqual((commit["step"], commit["window_cursor"]), (2, 4))
                    return torch.load(
                        folder / commit["file"], map_location="cpu", weights_only=False
                    )

                a, b = read("continuous"), read("split")
                for field in ["model", "optimizer"]:
                    torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)
                for field in ["model_sha256", "order_sha256", "controller", "last_lr"]:
                    self.assertEqual(a[field], b[field])
                with self.assertRaises(FileExistsError):
                    run("split")


if __name__ == "__main__":
    unittest.main()
