import unittest
import json
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from tools.compare_paper_routers import append_diagnostic, evaluate


class FakeBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter_list = [0, 1]
        self.task_representation_bank = FakeBank()
        self.head = nn.Identity()

    def _embed_input(self, images):
        return images

    def _features_from_embedded(self, images, adapter=None):
        if adapter is None:
            return images
        return torch.tensor([[2.0, 0.0], [0.0, 2.0]], device=images.device)[adapter].expand(images.shape[0], -1)

    def qgtm(self, features, representations):
        alpha = torch.tensor([[0.1, 0.9]], device=features.device).expand(features.shape[0], -1)
        return alpha, alpha


class FakeBank:
    def get(self, count):
        return torch.eye(count)


class RouterComparisonTests(unittest.TestCase):
    def test_diagnostics_are_individual_json_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.jsonl'
            append_diagnostic(path, {'task': 0, 'utility_loss': None})
            append_diagnostic(path, {'task': 1, 'utility_loss': 0.2, 'utility_target_mean': [0.4, 0.6]})
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertIsNone(rows[0]['utility_loss'])
            self.assertEqual(rows[1]['utility_target_mean'], [0.4, 0.6])

    def test_hard_selection_and_uniform_ties(self):
        dataset = TensorDataset(torch.arange(2), torch.tensor([[0.0, 0.0], [2.0, 2.0]]), torch.tensor([0, 1]))
        stats = [(torch.zeros(2), torch.ones(2)), (torch.full((2,), 2.0), torch.ones(2))]
        result = evaluate(FakeBackbone(), DataLoader(dataset, batch_size=2), stats,
                          torch.device('cpu'), 2, 1, 1, 0.01, 1.0)
        self.assertIsNone(result['uniform']['routing_accuracy'])
        self.assertIsNone(result['uniform']['argmax_top1'])
        self.assertEqual(result['quantum']['argmax_top1'], 50.0)
        self.assertEqual(result['mahalanobis']['argmax_top1'], 100.0)
        self.assertEqual(result['uniform']['top1'], 50.0)
        self.assertEqual(result['oracle_diagnostic']['min_ce_adapter_top1'], 100.0)
        self.assertEqual(result['oracle_diagnostic']['any_adapter_correct_top1'], 100.0)
        self.assertEqual(result['oracle_diagnostic']['selection_counts'], [1, 1])
        self.assertTrue(result['oracle_diagnostic']['uses_test_labels'])

    def test_evaluation_without_mahalanobis_statistics(self):
        dataset = TensorDataset(torch.arange(2), torch.tensor([[0.0, 0.0], [2.0, 2.0]]), torch.tensor([0, 1]))
        result = evaluate(FakeBackbone(), DataLoader(dataset, batch_size=2), [None, None],
                          torch.device('cpu'), 2, 1, 1, 0.01, 1.0, include_mahalanobis=False)
        self.assertNotIn('mahalanobis', result)
        self.assertEqual(result['oracle_diagnostic']['any_adapter_correct_top1'], 100.0)
        self.assertEqual(result['quantum']['argmax_top1'], 50.0)


if __name__ == '__main__':
    unittest.main()
