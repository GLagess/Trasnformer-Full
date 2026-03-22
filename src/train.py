import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from .model import TranslationTransformer


def make_padding_mask(ids, pad_id):
    return ids == pad_id


def train_epoch(model, loader, optimizer, criterion, device, pad_id):
    model.train()
    total_loss = 0.0
    n = 0
    for src_ids, tgt_full in loader:
        src_ids = src_ids.to(device)
        tgt_full = tgt_full.to(device)
        tgt_in = tgt_full[:, :-1]
        tgt_out = tgt_full[:, 1:]
        src_pad = make_padding_mask(src_ids, pad_id)
        tgt_pad = make_padding_mask(tgt_in, pad_id)
        sz = tgt_in.size(1)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(sz).to(device)

        optimizer.zero_grad()
        logits = model(src_ids, tgt_in, src_pad, tgt_pad, tgt_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * src_ids.size(0)
        n += src_ids.size(0)
    return total_loss / max(n, 1)


class PairDataset(Dataset):
    def __init__(self, src_tensor, tgt_tensor):
        self.src = src_tensor
        self.tgt = tgt_tensor

    def __len__(self):
        return self.src.size(0)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def run_training(
    tokenizer,
    src_ids_all,
    tgt_ids_all,
    epochs=15,
    batch_size=16,
    lr=3e-4,
    device=None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pad_id = tokenizer.pad_token_id
    vocab_size = len(tokenizer)
    model = TranslationTransformer(vocab_size=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    ds = PairDataset(src_ids_all, tgt_ids_all)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    losses = []
    for ep in range(1, epochs + 1):
        loss = train_epoch(model, loader, optimizer, criterion, device, pad_id)
        losses.append(loss)
        print("ep {}/{}  loss {:.4f}".format(ep, epochs, loss))
    return model, losses, optimizer


def memorizar_um_par(model, src_ids, tgt_ids, idx, criterion, device, pad_id, steps=500, lr=2e-3):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    src_b = src_ids[idx : idx + 1].to(device)
    tgt_b = tgt_ids[idx : idx + 1].to(device)
    tgt_in = tgt_b[:, :-1]
    tgt_out = tgt_b[:, 1:]
    src_pad = make_padding_mask(src_b, pad_id)
    tgt_pad = make_padding_mask(tgt_in, pad_id)
    sz = tgt_in.size(1)
    tgt_mask = nn.Transformer.generate_square_subsequent_mask(sz).to(device)
    last_loss = 0.0
    for _ in range(steps):
        opt.zero_grad()
        logits = model(src_b, tgt_in, src_pad, tgt_pad, tgt_mask)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        loss.backward()
        opt.step()
        last_loss = loss.item()
    return last_loss
