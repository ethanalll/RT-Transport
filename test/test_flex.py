import unittest

import torch

from rt.masked_control import MaskedControl
from rt.model import RelationalTransformer
from rt.transport import bank_mask, flex_banks, full_attention
from test.test_transport import fixture


class FlexTest(unittest.TestCase):
    def test_forward_and_backward(self):
        torch.manual_seed(42)
        batch = fixture()
        for cls, rotated in (
            (RelationalTransformer, True),
            (RelationalTransformer, False),
            (MaskedControl, False),
        ):
            with self.subTest(model=cls.__name__, rotated=rotated):
                model = cls(
                    2, 16, 384, 2, 32, max_f2p_nbrs=2,
                    use_rotations=rotated, use_flex=False,
                )
                loss, predictions = model(batch)
                loss.backward()
                expected = {n: p.grad for n, p in model.named_parameters()}
                model.zero_grad(set_to_none=True)
                model.use_flex = True
                actual, outputs = model(batch)
                actual.backward()
                torch.testing.assert_close(actual, loss)
                torch.testing.assert_close(outputs, predictions)
                for n, p in model.named_parameters():
                    torch.testing.assert_close(p.grad, expected[n], msg=lambda m: f"{n}: {m}")

    def test_partial_block_and_empty_context(self):
        torch.manual_seed(12)
        q, k, v = [torch.randn(2, 2, 131, 32, requires_grad=True) for _ in range(3)]
        padding = torch.arange(131)[None, :] >= torch.tensor([[129], [0]])
        ids = torch.randint(3, (2, 131, 131), dtype=torch.uint8)
        rotations = torch.randn(2, 2, 8, 4, 4, requires_grad=True)
        expected = full_attention(q, k, v, ids, padding, rotations)
        actual = flex_banks(q, k, v, bank_mask(ids, padding, 3), rotations)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        inputs = (q, k, v, rotations)
        torch.testing.assert_close(
            torch.autograd.grad(actual, inputs, grad),
            torch.autograd.grad(expected, inputs, grad),
            atol=1e-5, rtol=1e-5,
        )
