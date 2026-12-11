"""Independent CPU contracts for the isolated extrema correction.

Only synthetic tensors are used. No checkpoints, benchmark data, GPU kernels,
training, or original pipeline files are touched. Finite-input derivatives are
tested; gradients at NaN/infinity are intentionally outside this contract.
"""
from __future__ import annotations

import itertools
import sys
import unittest
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))
from scatter_extrema import scatter_extrema


def reference(src, index, dim, dim_size, reduction):
    """Plain Python scalar grouped reduction; no scatter operator as oracle."""
    dim %= src.ndim
    if index.ndim == 1:
        shape = [1] * src.ndim
        shape[dim] = len(index)
        expanded = index.reshape(shape).expand(src.shape)
    else:
        expanded = torch.broadcast_to(index, src.shape)
    maximum = reduction in ('amax', 'max')
    if src.is_floating_point():
        identity = -float('inf') if maximum else float('inf')
    else:
        identity = torch.iinfo(src.dtype).min if maximum else torch.iinfo(src.dtype).max
    shape = list(src.shape)
    shape[dim] = dim_size
    result = torch.full(shape, identity, dtype=src.dtype)
    for coordinate in itertools.product(*(range(size) for size in src.shape)):
        output_coordinate = list(coordinate)
        output_coordinate[dim] = int(expanded[coordinate])
        output_coordinate = tuple(output_coordinate)
        choose = max if maximum else min
        result[output_coordinate] = choose(result[output_coordinate].item(), src[coordinate].item())
    return result


class ExtremaContractTests(unittest.TestCase):
    def test_duplicate_indices_reduce_all_values_and_ignore_input_order(self):
        values = torch.tensor([100., 0., -5., 80., -20., 1.])
        groups = torch.tensor([0, 0, 2, 0, 2, 3])
        order = torch.tensor([4, 2, 0, 5, 1, 3])
        for reduction in ('amax', 'max', 'amin', 'min'):
            with self.subTest(reduction=reduction):
                actual = scatter_extrema(values, groups, dim=0, dim_size=5, reduce=reduction)
                torch.testing.assert_close(actual, reference(values, groups, 0, 5, reduction), rtol=0, atol=0)
                torch.testing.assert_close(actual, scatter_extrema(values[order], groups[order], dim=0, dim_size=5, reduce=reduction), rtol=0, atol=0)

    def test_vector_index_broadcasts_along_requested_nonzero_or_negative_dimension(self):
        src = torch.arange(24, dtype=torch.float64).reshape(2, 4, 3)
        groups = torch.tensor([2, 0, 2, 1])
        for dim in (1, -2):
            for reduction in ('amax', 'amin'):
                with self.subTest(dim=dim, reduction=reduction):
                    expected = reference(src, groups, dim, 4, reduction)
                    torch.testing.assert_close(scatter_extrema(src, groups, dim=dim, dim_size=4, reduce=reduction), expected, rtol=0, atol=0)
        last = torch.tensor([1, 0, 1])
        torch.testing.assert_close(scatter_extrema(src, last, dim=-1, dim_size=3), reference(src, last, -1, 3, 'amax'), rtol=0, atol=0)

    def test_full_and_broadcastable_indices_match_scalar_reference(self):
        src = torch.arange(24, dtype=torch.float64).reshape(2, 4, 3)
        full = torch.tensor([[[0, 1, 2], [1, 1, 0], [2, 0, 0], [0, 2, 1]], [[2, 0, 0], [1, 0, 1], [0, 1, 2], [1, 2, 0]]])
        broadcastable = full[:1]
        for groups in (full, broadcastable):
            for reduction in ('amax', 'amin'):
                torch.testing.assert_close(scatter_extrema(src, groups, dim=1, dim_size=4, reduce=reduction), reference(src, groups, 1, 4, reduction), rtol=0, atol=0)
        noncontiguous = src.transpose(0, 2)
        groups = torch.tensor([2, 0, 2, 1])
        self.assertFalse(noncontiguous.is_contiguous())
        torch.testing.assert_close(scatter_extrema(noncontiguous, groups, dim=1, dim_size=3), reference(noncontiguous, groups, 1, 3, 'amax'), rtol=0, atol=0)

    def test_empty_inputs_and_unobserved_groups_preserve_extrema_identity(self):
        src = torch.empty(2, 0, 3, dtype=torch.float64)
        groups = torch.empty(0, dtype=torch.long)
        for reduction in ('amax', 'amin'):
            result = scatter_extrema(src, groups, dim=1, dim_size=4, reduce=reduction)
            self.assertEqual(result.shape, (2, 4, 3))
            self.assertTrue((torch.isneginf(result) if reduction == 'amax' else torch.isposinf(result)).all())
            inferred = scatter_extrema(src, groups, dim=1, reduce=reduction)
            self.assertEqual(inferred.shape, (2, 0, 3))
        integers = torch.tensor([4, 8], dtype=torch.int16)
        groups = torch.tensor([1, 1])
        for reduction in ('amax', 'amin'):
            torch.testing.assert_close(scatter_extrema(integers, groups, dim_size=4, reduce=reduction), reference(integers, groups, -1, 4, reduction), rtol=0, atol=0)

    def test_supported_cpu_dtypes_and_inputs_are_not_mutated(self):
        supported = (torch.float16, torch.bfloat16, torch.float32, torch.float64,
                     torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
        for dtype in supported:
            values = torch.tensor([3, 1, 7], dtype=dtype)
            groups = torch.tensor([0, 0, 2])
            original, original_index = values.clone(), groups.clone()
            for reduction in ('amax', 'amin'):
                actual = scatter_extrema(values, groups, dim_size=4, reduce=reduction)
                self.assertEqual(actual.dtype, dtype)
                self.assertEqual(actual.device.type, 'cpu')
                torch.testing.assert_close(actual, reference(values, groups, -1, 4, reduction), rtol=0, atol=0)
                torch.testing.assert_close(values, original, rtol=0, atol=0)
                torch.testing.assert_close(groups, original_index, rtol=0, atol=0)

    def test_finite_ties_share_gradient_without_initializer_contribution(self):
        for reduction, values in [('amax', [2., 2., 0., -1.]), ('amin', [2., 2., 3., 5.])]:
            src = torch.tensor(values, dtype=torch.double, requires_grad=True)
            out = scatter_extrema(src, torch.tensor([0, 0, 0, 1]), dim=0, dim_size=3, reduce=reduction)
            out[:2].sum().backward()
            torch.testing.assert_close(src.grad, torch.tensor([.5, .5, 0., 1.], dtype=torch.double), rtol=0, atol=0)

    def test_unique_extrema_double_gradcheck(self):
        src = torch.arange(16, dtype=torch.double).reshape(2, 4, 2).requires_grad_()
        groups = torch.tensor([2, 0, 2, 1])
        for reduction in ('amax', 'amin'):
            with self.subTest(reduction=reduction):
                self.assertTrue(torch.autograd.gradcheck(lambda value: scatter_extrema(value, groups, dim=1, dim_size=3, reduce=reduction), (src,), eps=1e-6, atol=1e-6, rtol=1e-5))

    def test_invalid_inputs_fail_before_reduction(self):
        src = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
        good = torch.tensor([0, 0, 1])
        for kwargs in ({'reduce': 'sum'}, {'dim_size': -1}, {'dim_size': 1}, {'dim_size': 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                scatter_extrema(src, good, dim=1, **kwargs)
        for index in (torch.tensor([-1, 0, 1]), torch.tensor([0, 1]), torch.zeros(4, 4, dtype=torch.long)):
            with self.subTest(index=index), self.assertRaises(ValueError):
                scatter_extrema(src, index, dim=1, dim_size=3)
        for dim in (-3, 2):
            with self.subTest(dim=dim), self.assertRaises(IndexError):
                scatter_extrema(src, good, dim=dim)
        with self.assertRaises(TypeError):
            scatter_extrema(src, good.int(), dim=1)
        for dtype in (torch.bool, torch.complex64, torch.uint16, torch.uint32, torch.uint64):
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                scatter_extrema(src.to(dtype), good, dim=1)
        with self.assertRaises(ValueError):
            scatter_extrema(src, torch.empty(3, dtype=torch.long, device='meta'), dim=1)
        with self.assertRaises(ValueError):
            scatter_extrema(torch.tensor(1.), torch.tensor(0))


if __name__ == '__main__':
    unittest.main()
