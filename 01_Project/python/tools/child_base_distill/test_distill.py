"""Loss behavior, masks, timing tolerance and per-utterance accumulation."""
import unittest

import torch

from kd_loss import posterior_loss


class DistillationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def test_identical_distributions_zero_and_teacher_detached(self):
        student = torch.randn(2, 19, 69, requires_grad=True)
        teacher = student.detach().clone().requires_grad_()
        loss = posterior_loss(student, teacher, torch.tensor([19, 11]))
        self.assertLess(abs(float(loss.detach())), 1e-6)
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_padding_does_not_change_loss_or_valid_gradients(self):
        student = torch.randn(1, 8, 69, requires_grad=True)
        teacher = torch.randn_like(student)
        first = posterior_loss(student, teacher, torch.tensor([8]))
        first.backward()
        padded = torch.cat([student.detach(), torch.randn(1, 6, 69) * 20], dim=1).requires_grad_()
        target = torch.cat([teacher, torch.randn(1, 6, 69) * 20], dim=1)
        second = posterior_loss(padded, target, torch.tensor([8]))
        second.backward()
        self.assertTrue(torch.allclose(first, second, atol=1e-6))
        self.assertTrue(torch.allclose(student.grad, padded.grad[:, :8], atol=1e-7))
        self.assertEqual(int(padded.grad[:, 8:].count_nonzero()), 0)

    def test_microbatch_accumulation_is_example_weighted(self):
        original = torch.randn(4, 17, 69)
        teacher = torch.randn_like(original)
        lengths = torch.tensor([17, 12, 9, 15])
        full = original.clone().requires_grad_()
        a = posterior_loss(full, teacher, lengths) / 4
        a.backward()
        chunks = original.clone().requires_grad_()
        b = (posterior_loss(chunks[:1], teacher[:1], lengths[:1]) + posterior_loss(chunks[1:], teacher[1:], lengths[1:])) / 4
        b.backward()
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertTrue(torch.allclose(full.grad, chunks.grad, atol=1e-7))

    def test_small_spike_shift_is_less_penalized_by_pooling(self):
        teacher = torch.full((1, 21, 69), -8.)
        teacher[:, :, 0] = 8.
        teacher[:, 10, 0] = -8.
        teacher[:, 10, 5] = 8.
        student = teacher.roll(1, dims=1).requires_grad_()
        lengths = torch.tensor([21])
        raw = posterior_loss(student, teacher, lengths, pool_frames=1)
        pooled = posterior_loss(student, teacher, lengths, pool_frames=5)
        self.assertLess(float(pooled.detach()), float(raw.detach()))
        pooled.backward()
        self.assertGreater(float(student.grad.abs().sum()), 0.)

    def test_all_blank_and_all_token_inputs_remain_finite(self):
        for token in (0, 7):
            teacher = torch.full((2, 4, 69), -9.)
            teacher[:, :, token] = 9.
            student = torch.randn_like(teacher, requires_grad=True)
            loss = posterior_loss(student, teacher, torch.tensor([1, 4]))
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(float(loss.detach()), 0.)
            loss.backward()
            self.assertTrue(torch.isfinite(student.grad).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
