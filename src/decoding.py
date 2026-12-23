from dataclasses import dataclass

import torch
from sacrebleu.metrics import BLEU

from .cache import DynamicKV, StaticKV, decode_step, project_memory
from .data import length_batches
from .model import BOS, EOS, LENGTH_OFFSET, MASK, MAX_LENGTH, PAD, UNK, Transformer

SHORT_STEPS, STANDARD_STEPS, LONG_STEPS = 4, 8, 12


@dataclass(frozen=True)
class Autoregressive:
    model: Transformer
    static: bool = False
    block: int = 1

    def __call__(self, source, *, training_targets=False):
        hidden, padding = self.model.encode(source)
        decoder = self.model.transformer.decoder
        memory = project_memory(decoder, hidden)
        cache_type = StaticKV if self.static else DynamicKV
        cache = [cache_type() for _ in decoder.layers]

        token = source.new_full((len(source), 1), BOS)
        done = token.eq(EOS)
        output = []
        limit = MAX_LENGTH - 1 if training_targets else MAX_LENGTH

        for step in range(limit):
            logits = decode_step(self.model, token, step, memory, padding, cache)
            if training_targets:
                logits[:, :, [PAD, BOS, MASK]] = -torch.inf
                if step == 0:
                    logits[:, :, EOS] = -torch.inf

            token = logits.argmax(-1).masked_fill(done, PAD)
            output.append(token)
            done |= token.eq(EOS)
            if (step + 1) % self.block == 0 and done.all():
                break

        if training_targets:
            output.append((~done).long() * EOS)
        return torch.cat(output, dim=1)

    def without_cache(self, source):
        model = self.model
        encoded = model.encode(source)
        prefix = source.new_full((len(source), 1), BOS)
        done = prefix.eq(EOS)

        for _ in range(MAX_LENGTH):
            logits = model.decode(prefix, encoded, last_only=True)
            token = logits.argmax(-1).masked_fill(done, PAD)
            prefix = torch.cat((prefix, token), dim=1)
            done |= token.eq(EOS)
            if done.all():
                break

        return prefix[:, 1:]


def step_count(length, short, medium):
    steps = SHORT_STEPS + (STANDARD_STEPS - SHORT_STEPS) * (length > short)
    return steps + (LONG_STEPS - STANDARD_STEPS) * (length > medium)


@dataclass(frozen=True)
class MaskedDiffusion:
    model: Transformer
    steps: int = STANDARD_STEPS
    candidates: int = 9
    policy: str = "fixed"
    repeat_penalty: float = 0.3
    length_bonus: float = 0.04
    length_prior_weight: float = 0.025

    def remask(self, scores, pending, valid, lengths, remaining):
        policy = self.policy
        if policy == "front":
            positions = torch.arange(valid.size(1), device=valid.device)
            return valid & (positions >= (lengths - remaining)[:, None])

        if policy == "random":
            priority = torch.rand_like(scores).masked_fill(~pending, 2)
        else:
            eligible = valid if policy == "revise" else pending
            priority = scores.masked_fill(~eligible, 1)
        return priority.argsort(1).argsort(1) < remaining[:, None]

    def denoise(self, context, lengths):
        positions = torch.arange(int(lengths.max()), device=lengths.device)
        valid = positions < lengths[:, None]
        tokens = valid.long() * MASK
        scores = torch.zeros_like(tokens, dtype=torch.float)

        for step in range(1, self.steps + 1):
            pending = tokens.eq(MASK)
            logits = self.model.decode(tokens, context, masked=True)
            confidence, guess = logits[:, :, UNK:].log_softmax(-1).max(-1)
            scores = torch.where(pending, confidence, scores)
            tokens = torch.where(pending, guess + UNK, tokens)

            if step < self.steps:
                remaining = lengths * (self.steps - step) // self.steps
                hidden = self.remask(scores, pending, valid, lengths, remaining)
                tokens = tokens.masked_fill(hidden, MASK)

        repeats = ((tokens[:, 1:] == tokens[:, :-1]) & valid[:, 1:]).sum(1)
        return tokens, scores.sum(1) / lengths, repeats

    def __call__(self, source):
        (memory, padding), length_logits = self.model.encode_diffusion(source)
        context = (
            memory.repeat_interleave(self.candidates, 0),
            padding.repeat_interleave(self.candidates, 0),
        )

        length_prior, offsets = length_logits.log_softmax(1).topk(self.candidates, 1)
        source_lengths = (~padding).sum(1, keepdim=True) - 1
        candidate_lengths = (source_lengths + offsets - LENGTH_OFFSET).clamp(1, MAX_LENGTH - 1)

        batch_size, num_candidates = candidate_lengths.shape
        flat_lengths = candidate_lengths.flatten()
        tokens, confidence, repeats = self.denoise(context, flat_lengths)

        candidate_scores = (
            confidence
            + self.length_prior_weight * length_prior.flatten()
            - self.repeat_penalty * repeats
            + self.length_bonus * flat_lengths
        )

        best_candidate = candidate_scores.view(batch_size, num_candidates).argmax(1)
        candidates = tokens.unflatten(0, (batch_size, num_candidates))
        index = best_candidate[:, None, None].expand(-1, 1, tokens.size(1))
        return candidates.gather(1, index).squeeze(1)


@dataclass(frozen=True)
class DraftVerification:
    model: Transformer
    draft: MaskedDiffusion | None = None

    def __call__(self, source):
        context = self.model.encode(source)
        tokens = source.new_full((len(source), MAX_LENGTH), EOS)
        if self.draft is not None:
            proposal = self.draft(source)
            tokens[:, : proposal.size(1)] = proposal.masked_fill(proposal.eq(PAD), EOS)

        bos = source.new_full((len(source), 1), BOS)

        for _ in range(MAX_LENGTH):
            prefix = torch.cat((bos, tokens[:, :-1]), dim=1)
            updated = self.model.decode(prefix, context).argmax(-1)

            changed = (updated != tokens).long()
            tokens = updated
            stable_prefix = changed.cumsum(1) == changed
            confirmed_eos = tokens.eq(EOS) & stable_prefix
            if confirmed_eos.any(1).all():
                break

        end = tokens.eq(EOS).long()
        return tokens.masked_fill(end.cumsum(1) > end, PAD)


@torch.inference_mode()
def translate_corpus(translate, data, vocab, batch_size):
    translate.model.eval()
    source, records = data
    lines = [None] * len(source)

    for ids, width in length_batches(source, batch_size):
        tokens = translate(source[ids, :width])
        translations = vocab.decode_batch(tokens.tolist())

        for index, line in zip(ids.tolist(), translations, strict=True):
            lines[index] = line

    refs = [row["ref"] for row in records]
    return BLEU().corpus_score(lines, [refs]).score, lines
