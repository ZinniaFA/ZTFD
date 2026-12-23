"""Small CPU tests. The integration case also needs the project's torch environment."""
import importlib.util
import sys
import unittest
from unittest.mock import patch

import numpy as np

from models.glsp import pool_regions, refine_subprototypes
from scripts import run_ztfd_ablation as runner


class GLSPTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([7])
        self.centers = np.zeros((1, 15, 3), dtype=np.float32)
        self.centers[:, :, 0] = 1
        self.local = np.array([[.8, .6, 0], [.8, -.6, 0], [-1., 0, 0]], dtype=np.float32)

    def refine(self, local, strength=.5):
        return refine_subprototypes(self.centers, self.labels, self.labels, [local], strength)

    def test_grid_ignores_padding_and_applies_channel_weights(self):
        valid = np.zeros((6, 8), dtype=bool)
        valid[:2, :2] = True
        features = np.full((2, 6, 8), 999.)
        features[:, :2, :2] = 1.
        result = pool_regions(features, valid, np.array([3., 4.]))
        np.testing.assert_allclose(result, np.tile([.6, .8], (4, 1)))
        valid[0, 0] = False
        valid[1] = False
        self.assertEqual(pool_regions(features, valid, np.ones(2)).shape, (0, 2))

    def test_one_shot_anchor_diversity_and_reproducibility(self):
        out, stats = self.refine(self.local)
        self.assertEqual(stats[0]["refined_slots"], 2)
        self.assertEqual(len(np.unique(out[0], axis=0)), 3)
        np.testing.assert_array_equal(out[:, 0], self.centers[:, 0])
        np.testing.assert_allclose(np.linalg.norm(out, axis=-1), 1, atol=1e-6)
        np.testing.assert_array_equal(out, self.refine(self.local)[0])

    def test_fallback_and_disabled_paths(self):
        for local in (self.local[:0], self.local[:1], self.centers[0], -self.centers[0]):
            np.testing.assert_array_equal(self.refine(local)[0], self.centers)
        np.testing.assert_array_equal(self.refine(self.local, 0)[0], self.centers)
        with self.assertRaises(ValueError):
            self.refine(self.local, 1.1)

    def test_mixed_class_order_and_shot_gate(self):
        out, stats = refine_subprototypes(
            self.centers.repeat(2, axis=0), np.array([2, 7]), np.array([7, 2, 7]),
            [self.local, self.local[:0], self.local], .5,
        )
        self.assertEqual([s["shots"] for s in stats], [1, 2])
        np.testing.assert_array_equal(out[0], self.centers[0])
        self.assertGreater(out[1, 1, 1], 0)
        self.assertLess(out[1, 1, 1], self.refine(self.local)[0][0, 1, 1])

    def test_variant_opt_in_and_isolation(self):
        with patch.object(sys, "argv", ["run"]):
            self.assertNotIn("glsp", runner.resolve_variants(runner.parse_args()))
        with patch.object(sys, "argv", ["run", "--variants", "glsp", "--shot", "1", "--seed", "2"]):
            args = runner.parse_args()
        self.assertTrue(args.skip_prepare)
        self.assertEqual(args.output_root, "outputs/innovations/1shot_seed2")
        self.assertEqual(runner.GLSP.num_subprototypes, 15)
        self.assertEqual(runner.zentropy_config(runner.GLSP), runner.zentropy_config(runner.VARIANTS["zentropy_z5"]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires the ztfd torch environment")
    def test_batched_masked_zentropy_integration(self):
        import torch
        from models.prototypes.visual_prototype import VisualPrototypeModule
        from scripts.build_visual_prototypes import build_prototypes_in_batches

        class Backbone(torch.nn.Module):
            def forward(self, images):
                x = torch.arange(16)
                features = torch.eye(16).reshape(1, 16, 4, 4) + .1
                return {"feature_map": features, "attention_map": x.float().reshape(1, 1, 4, 4) / 16}

        module = VisualPrototypeModule(
            backbone=Backbone(), feature_dim=16, num_subprototypes=15, return_debug=True,
            prototype_method="masked_zentropy", masked_zentropy_alpha=.1,
        ).eval()
        images = torch.zeros(2, 3, 56, 56)
        boxes = torch.tensor([[0., 0., 56., 56.], [0., 0., 56., 56.]])
        labels = torch.tensor([7, 2])
        args = (module, images, boxes, labels, "cpu", 1)
        with torch.no_grad():
            _, _, debug = module.extract_instance_vectors(images[:1], boxes[:1], labels[:1])
            torch.testing.assert_close(debug["effective_channel_weights"], .9 + .1 * debug["channel_weights"])
            base = build_prototypes_in_batches(*args)
            zero = build_prototypes_in_batches(*args, glsp_strength=0.)
            out, ids, _, info = build_prototypes_in_batches(*args, glsp_strength=.5)
        self.assertEqual(ids.tolist(), [2, 7])
        self.assertTrue(torch.equal(base[0], zero[0]))
        self.assertTrue(torch.equal(base[3]["role_subprototypes"], zero[3]["role_subprototypes"]))
        self.assertEqual(tuple(info["role_subprototypes"].shape), (2, 15, 16))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(all(c["refined_slots"] > 0 for c in info["glsp"]["classes"]))


if __name__ == "__main__":
    unittest.main()
