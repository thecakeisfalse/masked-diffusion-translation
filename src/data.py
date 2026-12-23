import gzip
import json
import random
from html import unescape
from itertools import batched, repeat

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch.utils.data import (
    BatchSampler,
    DataLoader,
    SubsetRandomSampler,
    TensorDataset,
    default_collate,
)

from .model import EOS, MAX_LENGTH, PAD, SPECIAL_TOKENS, VOCAB_SIZE

SPLIT_SEED = 911
TEST_ARTICLES = 100
VALID_ARTICLES = 50
TOKENIZER_BATCH_SIZE = 4096
BUCKET_WIDTH = 8
MAX_BATCH_SIZE = 256
TOKENS_PER_BATCH = 6144


def tokenizer(run):
    return Tokenizer.from_file(str(run / "vocab.json"))


def dataset(run, part, device):
    records = json.loads((run / f"{part}.json").read_text())
    source = torch.load(run / f"{part}.pt", weights_only=True)
    return source.to(device, dtype=torch.long), records


def length_batches(source, batch_size):
    lengths, order = source.ne(PAD).sum(1).sort()
    widths = torch.stack([group[-1] for group in lengths.split(batch_size)])
    return list(zip(order.split(batch_size), widths.tolist(), strict=True))


def split_articles(archive):
    docs = {}
    article = 0
    with gzip.open(archive, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                article += 1
                continue
            parts = [" ".join(unescape(s).lower().split()) for s in line.split("\t")]
            if len(parts) == 2 and all(parts):
                docs.setdefault(article, []).append(parts)

    keys = sorted(docs)
    random.Random(SPLIT_SEED).shuffle(keys)
    train_start = TEST_ARTICLES + VALID_ARTICLES
    splits = {
        "test": keys[:TEST_ARTICLES],
        "valid": keys[TEST_ARTICLES:train_start],
        "train": keys[train_start:],
    }

    seen = set()
    pairs = {}

    for name, ids in splits.items():
        pairs[name] = []

        for doc in ids:
            for source, target in docs[doc]:
                if source in seen:
                    continue
                seen.add(source)
                pairs[name].append((doc, source, target))

    return pairs


def padded(ids):
    return ids + [EOS] + [PAD] * (MAX_LENGTH - len(ids) - 1)


def build_tokenizer(rows):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    tok.train_from_iterator(
        (text for _, s, t in rows for text in (s, t)),
        trainers.BpeTrainer(
            vocab_size=VOCAB_SIZE,
            special_tokens=SPECIAL_TOKENS,
        ),
    )
    return tok


def prepare(archive, run):
    pairs = split_articles(archive)
    tok = build_tokenizer(pairs["train"])
    tok.save(str(run / "vocab.json"))

    seen_ids = set()

    for name, rows in pairs.items():
        training = name == "train"
        inputs, targets, meta = [], [], []

        for group in batched(rows, TOKENIZER_BATCH_SIZE):
            sources = tok.encode_batch([s for _, s, _ in group])
            translations = tok.encode_batch([t for _, _, t in group]) if training else repeat(None)

            for (doc, src, ref), source, target in zip(group, sources, translations):
                if not 0 < len(source.ids) < MAX_LENGTH:
                    continue
                if training and not 0 < len(target.ids) < MAX_LENGTH:
                    continue

                code = tuple(source.ids)
                if code in seen_ids:
                    continue

                seen_ids.add(code)
                inputs.append(padded(source.ids))
                if training:
                    targets.append(padded(target.ids))
                else:
                    meta.append({"doc": doc, "src": src, "ref": ref})

        x = torch.tensor(inputs, dtype=torch.int32)
        print(name, len(x))
        if training:
            torch.save((x, torch.tensor(targets, dtype=torch.int32)), run / "train.pt")
        else:
            torch.save(x, run / f"{name}.pt")
            (run / f"{name}.json").write_text(json.dumps(meta, ensure_ascii=False))


def training_data(corpus):
    source, target = torch.load(corpus, weights_only=True)
    lengths = torch.maximum(source.ne(PAD).sum(1), target.ne(PAD).sum(1))
    buckets = (lengths - 1) // BUCKET_WIDTH

    groups = []

    for bucket in buckets.unique():
        width = BUCKET_WIDTH * (int(bucket) + 1)
        ids = torch.where(buckets == bucket)[0]
        size = min(MAX_BATCH_SIZE, TOKENS_PER_BATCH // width)
        groups.append(BatchSampler(SubsetRandomSampler(ids.tolist()), size, drop_last=False))

    return TensorDataset(source.long(), target.long()), groups


def collate_pairs(pairs):
    source, target = default_collate(pairs)
    width = max(source.ne(PAD).sum(1).max(), target.ne(PAD).sum(1).max())
    return source[:, :width], target[:, :width]


def train_loader(data):
    dataset, groups = data
    batches = [batch for group in groups for batch in group]
    random.shuffle(batches)
    return DataLoader(
        dataset,
        batch_sampler=batches,
        collate_fn=collate_pairs,
        pin_memory=torch.cuda.is_available(),
    )
