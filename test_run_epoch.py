import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from the_annotated_transformer import TrainState, run_epoch


class RunEpochTest(unittest.TestCase):
    def run_batches(self, count, accum_iter, mode="train"):
        weight = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([weight], lr=1.0)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
        model = Mock()
        model.forward.side_effect = lambda *args: weight * 1.0
        batch = SimpleNamespace(
            src=torch.ones(1),
            tgt=None,
            src_mask=None,
            tgt_mask=None,
            tgt_y=None,
            ntokens=1,
        )
        _, state = run_epoch(
            (batch for _ in range(count)),
            model,
            lambda out, *_: (out.detach(), out),
            optimizer,
            scheduler,
            mode=mode,
            accum_iter=accum_iter,
            train_state=TrainState(),
        )
        self.assertIsNone(weight.grad)
        return weight.item(), scheduler.last_epoch, state.accum_step

    def test_partial_group_at_epoch_end(self):
        # Updates subtract 2 * 1.0, 2 * 0.5 and 1 * 0.25.
        self.assertEqual(self.run_batches(5, 2), (-2.25, 3, 3))

    def test_complete_groups(self):
        self.assertEqual(self.run_batches(4, 2, "train+log"), (-2.0, 2, 2))

    def test_no_accumulation(self):
        self.assertEqual(self.run_batches(2, 1), (-0.5, 2, 2))

    def test_nonpositive_group_size(self):
        with self.assertRaisesRegex(ValueError, "accum_iter"):
            self.run_batches(2, 0)

    def test_eval_does_not_step(self):
        self.assertEqual(self.run_batches(3, 2, "eval"), (1.0, 0, 0))
