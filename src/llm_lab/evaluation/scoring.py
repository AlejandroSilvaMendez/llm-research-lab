"""Negative log-likelihood per document for the model and for count baselines."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from llm_lab.train.cache import PAD

from .reserved import LANGUAGES


@torch.inference_mode()
def model_scores(generator, fragments, *, batch_size, pad_multiple, guard=None):
    """(nll in nats, targets) per fragment. Batches are grouped by length to limit padding."""
    order = np.argsort(fragments.lengths, kind="stable")
    nll = np.zeros(len(fragments), np.float64)
    targets = np.zeros(len(fragments), np.int64)
    model, device = generator.model, generator.device
    if model.training:
        raise RuntimeError("Evaluation requires the model in evaluation mode")
    for begin in range(0, len(order), batch_size):
        reason = guard() if guard else None
        if reason:
            raise RuntimeError(f"Evaluation stopped: {reason}")
        rows = order[begin : begin + batch_size]
        ids = torch.from_numpy(fragments.collate(rows, pad_multiple)).to(device)
        logits = model(ids).logits[:, :-1].float()
        expected = ids[:, 1:]
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            expected.reshape(-1),
            ignore_index=PAD,
            reduction="none",
        ).reshape(expected.shape)
        nll[rows] = losses.double().sum(dim=1).cpu().numpy()
        targets[rows] = expected.ne(PAD).sum(dim=1).cpu().numpy()
    if not np.isfinite(nll).all():
        raise RuntimeError("Non-finite loss during evaluation")
    return nll, targets


def transitions(fragments):
    """(previous, target, fragment index) for every transition."""
    previous, target, owner = [], [], []
    for index in range(len(fragments)):
        row = np.asarray(fragments.row(index), dtype=np.int64)
        previous.append(row[:-1])
        target.append(row[1:])
        owner.append(np.full(len(row) - 1, index))
    return np.concatenate(previous), np.concatenate(target), np.concatenate(owner)


class CountBaselines:
    """Add-one unigram and bigram models fitted on train targets only."""

    def __init__(self, train_fragments, vocab):
        previous, target, _ = transitions(train_fragments)
        unigram = np.bincount(target, minlength=vocab).astype(np.float64) + 1.0
        self.unigram = np.log(unigram / unigram.sum())
        self.pairs = np.bincount(previous * vocab + target, minlength=vocab * vocab)
        self.rows = self.pairs.reshape(vocab, vocab).sum(axis=1)
        self.vocab = vocab

    def scores(self, fragments):
        previous, target, owner = transitions(fragments)
        count = len(fragments)
        bigram = (self.pairs[previous * self.vocab + target] + 1.0) / (
            self.rows[previous] + self.vocab
        )
        return {
            "uniform": np.bincount(owner, minlength=count) * math.log(self.vocab),
            "unigram_add_one": np.bincount(owner, -self.unigram[target], count),
            "bigram_add_one": np.bincount(owner, -np.log(bigram), count),
        }


def per_document(values, fragments):
    return np.bincount(fragments.document, values, fragments.documents)


def interval(nll, targets, *, resamples, seed):
    """95 % bootstrap interval of the target-weighted loss, resampling whole documents."""
    generator = np.random.Generator(np.random.PCG64(seed))
    values = np.empty(resamples)
    for index in range(resamples):
        chosen = generator.integers(0, len(nll), len(nll))
        values[index] = nll[chosen].sum() / targets[chosen].sum()
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def bits_per_byte(nll, utf8_bytes):
    """Normalize total loss in nats by a shared UTF-8 byte denominator."""
    if not math.isfinite(nll) or nll < 0 or utf8_bytes <= 0:
        raise ValueError("Bits per byte requires finite loss and nonempty text")
    return nll / math.log(2) / utf8_bytes


def summarize(docs, fragments, nll, targets, *, resamples, seed):
    """Target-weighted loss, perplexity and bits per byte, overall and per language.

    Bits per byte divides the total loss of all targets, EOS included, by the UTF-8 bytes of
    the document texts.
    """
    document_nll = per_document(nll, fragments)
    document_targets = per_document(targets, fragments)
    result = {}
    for name in ("global", *LANGUAGES):
        mask = np.ones(len(docs), bool)
        if name != "global":
            mask = docs.languages == LANGUAGES.index(name)
        total, count = document_nll[mask].sum(), document_targets[mask].sum()
        size = int(docs.sizes[mask].sum())
        loss = float(total / count)
        result[name] = {
            "documents": int(mask.sum()),
            "targets": int(count),
            "utf8_bytes": size,
            "loss": loss,
            "perplexity": math.exp(loss),
            "bits_per_byte": bits_per_byte(float(total), size),
            "loss_95ci": interval(
                document_nll[mask], document_targets[mask], resamples=resamples, seed=seed
            ),
        }
    return result
