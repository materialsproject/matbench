"""CPU-only scope, provenance, delegation, and actual pooling regressions."""
import hashlib
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys
import types
import unittest
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from scatter_extrema import FIX_ID, patched_roost_scatter, scatter_extrema


def upstream_stub(src, index, dim=-1, dim_size=None, reduce="sum"):
    return (src, index, dim, dim_size, reduce)


class AdapterTests(unittest.TestCase):
    def test_scoped_delegation_provenance_and_restore(self):
        module = types.ModuleType("stub_segments")
        module.scatter_reduce = upstream_stub
        source = torch.tensor([3.0, 1.0])
        index = torch.tensor([0, 0])
        with patched_roost_scatter(module) as provenance:
            self.assertEqual(provenance["fix_id"], FIX_ID)
            path = Path(provenance["source"]["path"])
            self.assertEqual(provenance["source"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(module.scatter_reduce(source, index, reduce="max").tolist(), [3.0])
            self.assertEqual(module.scatter_reduce(source, index, reduce="min").tolist(), [1.0])
            for reduction in ("sum", "mean", "prod"):
                result = module.scatter_reduce(source, index, dim=0, dim_size=4, reduce=reduction)
                self.assertIs(result[0], source)
                self.assertIs(result[1], index)
                self.assertEqual(result[2:], (0, 4, reduction))
        self.assertIs(module.scatter_reduce, upstream_stub)

    def test_restore_on_exception_and_nested_install_rejected(self):
        module = types.ModuleType("stub_segments")
        module.scatter_reduce = upstream_stub
        with self.assertRaisesRegex(RuntimeError, "deliberate"):
            with patched_roost_scatter(module):
                installed = module.scatter_reduce
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    with patched_roost_scatter(module):
                        pass
                self.assertIs(module.scatter_reduce, installed)
                raise RuntimeError("deliberate")
        self.assertIs(module.scatter_reduce, upstream_stub)

    def test_unexpected_replacement_rejected_and_original_restored(self):
        module = types.ModuleType("stub_segments")
        module.scatter_reduce = upstream_stub
        with self.assertRaisesRegex(RuntimeError, "changed unexpectedly"):
            with patched_roost_scatter(module):
                module.scatter_reduce = lambda *args, **kwargs: None
        self.assertIs(module.scatter_reduce, upstream_stub)

    def test_actual_weighted_pool_overflow_regression_and_gradients(self):
        import aviary.segments as segments
        original = segments.scatter_reduce
        gate = nn.Linear(1, 1, bias=False)
        pool = segments.WeightedAttentionPooling(gate, nn.Identity())
        with torch.no_grad():
            gate.weight.fill_(1.0)
            pool.pow.fill_(1.0)
        source = torch.tensor([[100.0], [0.0]])
        index = torch.tensor([0, 0])
        weights = torch.tensor([[0.5], [0.5]])
        # Fixed upstream source currently produces NaN via exp(100), Inf/Inf.
        self.assertFalse(torch.isfinite(pool(source, index, weights)).all())
        with patched_roost_scatter() as provenance:
            self.assertIsNotNone(provenance["original_scatter_source"])
            watched = source.clone().requires_grad_(True)
            actual = pool(watched, index, weights)
            self.assertTrue(torch.isfinite(actual).all())
            reference = (torch.softmax(watched, dim=0) * watched).sum(dim=0, keepdim=True)
            torch.testing.assert_close(actual, reference)
            actual.sum().backward()
            self.assertTrue(torch.isfinite(watched.grad).all())
            self.assertTrue(torch.isfinite(pool.pow.grad).all())
        self.assertIs(segments.scatter_reduce, original)

    def test_max_subtraction_is_nonpositive_and_permutation_independent(self):
        source = torch.tensor([[100.0, -2.0], [0.0, -100.0], [5.0, 6.0]])
        index = torch.tensor([0, 0, 1])
        maximum = scatter_extrema(source, index, dim=0)
        self.assertTrue(((source - maximum[index]) <= 0).all())
        for order in (torch.tensor([2, 0, 1]), torch.tensor([1, 0, 2])):
            torch.testing.assert_close(scatter_extrema(source[order], index[order], dim=0), maximum)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
