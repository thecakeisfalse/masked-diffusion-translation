import gzip
import json
import random
from itertools import combinations_with_replacement
from time import perf_counter

import torch
from sacrebleu.metrics import BLEU

from .data import length_batches
from .decoding import STANDARD_STEPS, step_count
from .model import EOS, MAX_LENGTH, PAD

WARMUP_SENTENCES = 20
WARMUP_BATCHES = 5
SEED_STRIDE = 10_000
THRESHOLD_STEP = 5
LOAD_WARMUP_BATCHES = 3
LOAD_TRIALS = 3


def recorded(folder, name):
    with gzip.open(folder / f"{name}.json.gz", "rt", encoding="utf-8") as file:
        return json.load(file)


@torch.inference_mode()
def _measure(methods, batch, rng, seed=None):
    for name, translate in rng.sample(list(methods.items()), len(methods)):
        if seed is not None:
            torch.manual_seed(seed)
        if batch.is_cuda:
            torch.cuda.synchronize(batch.device)

        start = perf_counter()
        predictions = translate(batch).cpu().tolist()
        yield name, predictions, (perf_counter() - start) * 1000


def latency(methods, source, seed, archive=None):
    if archive is not None:
        trial = recorded(archive, seed)
        predictions = {name: trial[name]["ids"] for name in methods}
        times = {name: torch.tensor(trial[name]["ms"], dtype=torch.float64) for name in methods}
        return predictions, times

    rng = random.Random(seed)
    widths = source.ne(PAD).sum(1).tolist()
    order = rng.sample(range(len(source)), len(source))
    warmup = order[:WARMUP_SENTENCES]

    predictions = {name: [None] * len(source) for name in methods}
    times = {name: torch.empty(len(source), dtype=torch.float64) for name in methods}

    for step, i in enumerate(warmup + order):
        sentence_seed = seed * SEED_STRIDE + i
        sentence = source[i : i + 1, : widths[i]]

        for name, output, ms in _measure(methods, sentence, rng, sentence_seed):
            if step < len(warmup):
                continue

            tokens = output[0]
            predictions[name][i] = tokens[: tokens.index(EOS) + 1] if EOS in tokens else tokens
            times[name][i] = ms

    return predictions, times


def throughput(methods, source, size, seed, archive=None):
    if archive is not None:
        return recorded(archive, "throughput")[f"{size}-{seed}"]

    rng = random.Random(seed)
    batches = length_batches(source, size)
    rng.shuffle(batches)
    warmup = batches[:WARMUP_BATCHES]
    elapsed = dict.fromkeys(methods, 0.0)

    for step, (ids, width) in enumerate(warmup + batches):
        for name, _, ms in _measure(methods, source[ids, :width], rng):
            if step >= len(warmup):
                elapsed[name] += ms

    return {name: len(source) * 1000 / ms for name, ms in elapsed.items()}


def latency_stats(*runs):
    times = torch.stack(runs)
    quantiles = torch.quantile(times, times.new_tensor([0.5, 0.95, 0.99]), dim=1)
    p50, p95, p99 = quantiles.median(1).values.tolist()
    return {"p50, мс": p50, "p95, мс": p95, "p99, мс": p99}


def bleu_score(lines, references):
    return BLEU().corpus_score(lines, [references]).score


def select_thresholds(lengths, translations, times, references):
    bleu = BLEU()
    statistics = {
        n: torch.tensor(bleu._extract_corpus_statistics(lines, [references]))
        for n, lines in translations.items()
    }

    limit = times[STANDARD_STEPS].mean().item()
    best = (0, 0, -1.0)

    thresholds = range(0, MAX_LENGTH, THRESHOLD_STEP)

    for short, medium in combinations_with_replacement(thresholds, 2):
        steps = step_count(lengths, short, medium)
        ms = sum(times[n][steps == n].sum().item() for n in times) / len(lengths)
        if ms > limit + 1e-8:
            continue

        totals = sum(statistics[n][steps == n].sum(0) for n in times)
        score = bleu._compute_score_from_stats(totals.tolist()).score
        if score > best[2]:
            best = short, medium, score

    return best


@torch.inference_mode()
def sustained_rate(translate, phrases, size, seconds=1.0):
    count = len(phrases)
    ids = torch.arange(count * size, device=phrases.device) % count
    batches = phrases[ids].split(size)

    for batch in batches[:LOAD_WARMUP_BATCHES]:
        translate(batch).cpu().tolist()

    rates = []

    for _ in range(LOAD_TRIALS):
        start = perf_counter()
        processed = 0
        elapsed = 0.0

        while elapsed < seconds or processed * size < count:
            batch = batches[processed % count]
            translate(batch).cpu().tolist()
            processed += 1
            elapsed = perf_counter() - start

        rates.append(processed * size / elapsed)

    return rates
