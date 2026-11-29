import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from jd_extract.ner import LABELS, LABEL_IDS, NerExtractor, _CRF, _Window, _entities_from_tags


class NerTests(unittest.TestCase):
    def test_crf_matches_exhaustive_paths_and_ignores_padding(self):
        crf = _CRF()
        generator = torch.Generator().manual_seed(42)
        emissions = torch.randn(1, 3, len(LABELS), generator=generator)
        mask = torch.tensor([[True, True, False]])
        tags = torch.tensor([[LABEL_IDS["B-K"], LABEL_IDS["I-K"], LABEL_IDS["B-L"]]])
        scores = {}
        for a, b in itertools.product(range(len(LABELS)), repeat=2):
            if not crf.invalid_start[a] and not crf.invalid_transition[a, b]:
                scores[a, b] = emissions[0, 0, a] + emissions[0, 1, b]
        expected_loss = (torch.logsumexp(torch.stack(list(scores.values())), dim=0)
                         - scores[tuple(tags[0, :2].tolist())]) / 2
        torch.testing.assert_close(crf.loss(emissions, tags, mask), expected_loss)
        self.assertEqual(crf.decode(emissions, mask), [list(max(scores, key=scores.get))])

    def test_strict_span_conversion_ignores_orphan_i_tag(self):
        labels = [LABEL_IDS[label] for label in ("I-S", "B-K", "I-K", "I-S")]
        self.assertEqual(_entities_from_tags("甲乙丙丁", labels, 3),
                         [{"type": "K", "start": 4, "end": 6, "text": "乙丙"}])

    def test_long_paragraph_stitches_cross_window_span_with_original_offsets(self):
        class Model:
            def eval(self):
                pass

            def emissions(self, tokens, attention, first):
                tags = tokens.gather(1, first)
                return torch.nn.functional.one_hot(tags, len(LABELS)).float()

            def decode(self, scores, mask):
                return [row[m].argmax(-1).tolist() for row, m in zip(scores, mask)]

        ner = NerExtractor.__new__(NerExtractor)
        ner.device = torch.device("cpu")
        ner._model = Model()
        ner._tokenizer = SimpleNamespace(pad_token_id=0)
        ner.metadata = {"max_chars": 5, "overlap": 2}
        tags = [LABEL_IDS[label] for label in ("O", "O", "O", "B-S", "I-S", "I-S", "I-S", "O", "O")]
        windows = [
            _Window(0, 0, 1, [0, 0, 0], [1], [0]),
            _Window(1, 0, 5, [0, *tags[:5], 0], [1, 2, 3, 4, 5], [0] * 5),
            _Window(1, 3, 8, [0, *tags[3:8], 0], [1, 2, 3, 4, 5], [0] * 5),
            _Window(1, 6, 9, [0, *tags[6:], 0], [1, 2, 3], [0] * 3),
        ]
        text = "🐼\r\n使用过数据工程项目"
        with patch("jd_extract.ner._encode", return_value=windows):
            self.assertEqual(ner.extract(text), [{"type": "S", "start": 6, "end": 10, "text": "数据工程"}])
