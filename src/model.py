import torch
from torch import nn
from torch.nn import functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VOCAB_SIZE = 6144
MAX_LENGTH = 96
LENGTH_OFFSET = 20
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<mask>", "<unk>"]
PAD, BOS, EOS, MASK, UNK = range(len(SPECIAL_TOKENS))


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 192

        self.word = nn.Embedding(VOCAB_SIZE, width)
        self.position = nn.Embedding(MAX_LENGTH, width)
        self.dropout = nn.Dropout(0.1)
        self.length = nn.Linear(width, 2 * LENGTH_OFFSET + 1)

        self.transformer = nn.Transformer(
            d_model=width,
            nhead=4,
            num_encoder_layers=3,
            num_decoder_layers=3,
            dim_feedforward=3 * width,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        for module in self.transformer.modules():
            if isinstance(module, nn.MultiheadAttention):
                module.dropout = 0.0

        nn.init.normal_(self.word.weight, std=0.05)
        nn.init.normal_(self.position.weight, std=0.025)

        mask = nn.Transformer.generate_square_subsequent_mask(MAX_LENGTH)
        self.register_buffer("causal", mask.bool(), persistent=False)

    def encode(self, source):
        padding = source.eq(PAD)
        x = self.word(source) + self.position.weight[: source.size(1)]
        memory = self.transformer.encoder(self.dropout(x), src_key_padding_mask=padding)
        return memory, padding

    def encode_diffusion(self, source):
        memory, padding = self.encode(source)

        valid = (~padding).unsqueeze(-1)
        pooled = (memory * valid).sum(1) / valid.sum(1)
        return (memory, padding), self.length(pooled)

    def decode(self, tokens, context, *, masked=False, last_only=False):
        memory, padding = context
        size = tokens.size(1)
        x = self.word(tokens) + self.position.weight[:size]

        hidden = self.transformer.decoder(
            self.dropout(x),
            memory,
            tgt_mask=None if masked else self.causal[:size, :size],
            tgt_key_padding_mask=tokens.eq(PAD) if masked else None,
            memory_key_padding_mask=padding,
            tgt_is_causal=not masked,
        )
        return F.linear(hidden[:, -1:] if last_only else hidden, self.word.weight)

    def forward(self, source, tokens):
        return self.decode(tokens, self.encode(source))


def load_model(prefix, epoch, device=DEVICE):
    model = Transformer()
    weights = torch.load(f"{prefix}-{epoch}.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.to(device).eval()
