import json
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR

from .data import dataset, length_batches, tokenizer, train_loader, training_data
from .decoding import Autoregressive, MaskedDiffusion, translate_corpus
from .model import BOS, DEVICE, EOS, LENGTH_OFFSET, MASK, PAD, Transformer, load_model

TRAIN_SEED = 47
LABEL_SMOOTHING = 0.05
FULL_MASK_PROBABILITY = 0.25
LENGTH_LOSS_WEIGHT = 0.2
VALIDATION_INTERVAL = 3

next_token = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=LABEL_SMOOTHING)
masked_token = nn.CrossEntropyLoss(reduction="none", label_smoothing=LABEL_SMOOTHING)
length_loss = nn.CrossEntropyLoss()


def autoregressive_loss(model, source, target):
    prefix = F.pad(target[:, :-1], (1, 0), value=BOS)
    logits = model(source, prefix)
    return next_token(logits.transpose(1, 2), target)


def sample_mask(target, words):
    count = (torch.rand_like(words, dtype=torch.float) * words).long() + 1
    full = torch.rand_like(words, dtype=torch.float) < FULL_MASK_PROBABILITY
    count = torch.where(full, words, count)

    noise = torch.rand_like(target, dtype=torch.float).masked_fill(target <= EOS, 2)
    return noise.argsort(1).argsort(1) < count[:, None], count


def diffusion_loss(model, source, target):
    lengths = target.ne(PAD).sum(1)
    hidden, count = sample_mask(target, lengths - 1)
    tokens = target.masked_fill(hidden, MASK).masked_fill(target == EOS, PAD)

    context, length_logits = model.encode_diffusion(source)
    logits = model.decode(tokens, context, masked=True)
    errors = masked_token(logits.transpose(1, 2), target)
    reconstruction = ((errors * hidden).sum(1) / count).mean()

    difference = lengths - source.ne(PAD).sum(1)
    classes = (difference + LENGTH_OFFSET).clamp(0, 2 * LENGTH_OFFSET)
    return reconstruction + LENGTH_LOSS_WEIGHT * length_loss(length_logits, classes)


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    device = model.word.weight.device
    total_loss = 0

    for source, target in loader:
        source = source.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = criterion(model, source, target)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.detach() * len(source)

    return total_loss.item() / len(loader.dataset)


def fit(translate, criterion, data, validation, checkpoint, *, epochs, batch_size):
    model = translate.model
    valid, vocab = validation

    optimizer = AdamW(model.parameters(), lr=8e-4, betas=(0.9, 0.98), fused=DEVICE.type == "cuda")
    scheduler = StepLR(optimizer, step_size=10, gamma=0.5)

    history = []

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader(data), criterion, optimizer)
        scheduler.step()

        if epoch != 1 and epoch % VALIDATION_INTERVAL:
            continue

        score, _ = translate_corpus(translate, valid, vocab, batch_size)
        bleu = round(score, 3)
        print(f"{checkpoint.name}  epoch {epoch}  loss {loss:.4f}  BLEU {bleu:.2f}")
        history.append({"epoch": epoch, "metrics": [bleu]})
        torch.save(model.state_dict(), f"{checkpoint}-{epoch}.pt")

    checkpoint.with_suffix(".json").write_text(json.dumps(history, indent=2))
    return max(history, key=lambda row: row["metrics"][0])["epoch"]


def train_autoregressive(run, human_pairs, validation):
    random.seed(TRAIN_SEED)
    torch.manual_seed(TRAIN_SEED)

    teacher = Autoregressive(Transformer().to(DEVICE))
    data = training_data(human_pairs)
    checkpoint = run / "ar"

    epoch = fit(
        teacher, autoregressive_loss, data, validation, checkpoint, epochs=15, batch_size=80
    )
    return load_model(checkpoint, epoch)


@torch.inference_mode()
def generate_teacher_targets(teacher, human_pairs, teacher_pairs):
    source, _ = torch.load(human_pairs, weights_only=True)
    target = torch.zeros_like(source, dtype=torch.long)
    translate = Autoregressive(teacher.eval(), block=8)

    for ids, width in length_batches(source, batch_size=224):
        batch = source[ids, :width].to(teacher.word.weight.device, dtype=torch.long)
        tokens = translate(batch, training_targets=True).cpu()
        target[ids, : tokens.size(1)] = tokens

    torch.save((source.long(), target), teacher_pairs)


def train_masked(pairs, validation, checkpoint, *, epochs=15, seed=TRAIN_SEED):
    random.seed(seed)
    torch.manual_seed(seed)

    student = MaskedDiffusion(Transformer().to(DEVICE))
    data = training_data(pairs)

    fit(student, diffusion_loss, data, validation, checkpoint, epochs=epochs, batch_size=8)


def train_all(run):
    human_pairs = run / "train.pt"
    teacher_pairs = run / "teacher.pt"
    validation = dataset(run, "valid", DEVICE), tokenizer(run)

    teacher = train_autoregressive(run, human_pairs, validation)
    generate_teacher_targets(teacher, human_pairs, teacher_pairs)

    train_masked(teacher_pairs, validation, run / "final/extended", epochs=60)

    train_masked(human_pairs, validation, run / "final/human")

    for seed in (48, 49):
        train_masked(teacher_pairs, validation, run / f"final/seed{seed}", seed=seed)
