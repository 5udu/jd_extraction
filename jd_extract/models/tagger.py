"""BIO 线性分类头和带合法转移约束的线性链 CRF。"""

import torch
from torch import nn
from torch.nn import functional as F

from .constants import LABELS

class _CRF(nn.Module):
    """带 BIO 合法起点与转移约束的批量线性链 CRF。"""

    def __init__(self):
        super().__init__()
        n = len(LABELS)
        self.start = nn.Parameter(torch.zeros(n))
        self.end = nn.Parameter(torch.zeros(n))
        self.transitions = nn.Parameter(torch.zeros(n, n))
        self.register_buffer("invalid_start", torch.tensor([tag.startswith("I-") for tag in LABELS]), persistent=False)
        self.register_buffer("invalid_transition", torch.tensor([
            [target.startswith("I-") and source not in (target, f"B-{target[2:]}") for target in LABELS]
            for source in LABELS
        ]), persistent=False)

    def _scores(self):
        # 仅学习合法转移，避免 Viterbi 输出无法解释的 BIO 序列。
        start = self.start.masked_fill(self.invalid_start, -10_000)
        transitions = self.transitions.masked_fill(self.invalid_transition, -10_000)
        return start, transitions

    def loss(self, emissions, tags, mask):
        start, transitions = self._scores()
        alpha = start + emissions[:, 0]
        gold = start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        tag_emissions = emissions.gather(2, tags.unsqueeze(-1)).squeeze(-1)
        for t in range(1, emissions.shape[1]):
            next_alpha = torch.logsumexp(alpha.unsqueeze(2) + transitions, dim=1) + emissions[:, t]
            alpha = torch.where(mask[:, t:t + 1], next_alpha, alpha)
            score = transitions[tags[:, t - 1], tags[:, t]] + tag_emissions[:, t]
            gold = gold + torch.where(mask[:, t], score, 0.0)
        last = tags.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1)
        log_z = torch.logsumexp(alpha + self.end, dim=1)
        return (log_z - gold - self.end[last]).sum() / mask.sum()

    def decode(self, emissions, mask):
        start, transitions = self._scores()
        scores = start + emissions[:, 0]
        backpointers = []
        for t in range(1, emissions.shape[1]):
            next_scores, predecessors = (scores.unsqueeze(2) + transitions).max(dim=1)
            scores = torch.where(mask[:, t:t + 1], next_scores + emissions[:, t], scores)
            backpointers.append(predecessors)
        last = (scores + self.end).argmax(dim=1).tolist()
        steps = torch.stack(backpointers).tolist() if backpointers else []
        paths = []
        for row, length in enumerate(mask.sum(dim=1).tolist()):
            path = [last[row]]
            for t in range(length - 2, -1, -1):
                path.append(steps[t][row][path[-1]])
            paths.append(path[::-1])
        return paths

class _Tagger(nn.Module):
    """在编码器上接入线性分类头和可选的 CRF 解码层。"""
    def __init__(self, encoder, head: str):
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.dropout = nn.Dropout(encoder.config.hidden_dropout_prob)
        self.classifier = nn.Linear(encoder.config.hidden_size, len(LABELS))
        self.crf = _CRF() if head == "crf" else None

    def emissions(self, input_ids, attention_mask, first_subwords):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        indices = first_subwords.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        return self.classifier(self.dropout(hidden.gather(1, indices)))

    def loss(self, emissions, labels, mask):
        if self.crf is not None:
            return self.crf.loss(emissions, labels, mask)
        return F.cross_entropy(emissions[mask], labels[mask])

    def decode(self, emissions, mask):
        if self.crf is not None:
            return self.crf.decode(emissions, mask)
        paths = emissions.argmax(dim=-1).tolist()
        return [path[:length] for path, length in zip(paths, mask.sum(dim=1).tolist())]

