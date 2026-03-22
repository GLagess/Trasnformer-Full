import torch
import torch.nn as nn

from .dataset_loader import load_multi30k_subset
from .inference import greedy_translate
from .tokenization import build_tokenizer, tokenize_batch_pairs
from .train import memorizar_um_par, run_training


def main():
    print("dataset multi30k, 1000 linhas")
    ds = load_multi30k_subset(1000)
    ens = [ex["en"] for ex in ds]
    des = [ex["de"] for ex in ds]

    print("tokenizer + start/eos no tgt")
    tokenizer = build_tokenizer()
    src_enc, tgt_enc = tokenize_batch_pairs(tokenizer, ens, des)
    src_ids = src_enc["input_ids"]
    tgt_ids = tgt_enc["input_ids"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    print("treinando...")
    model, losses, _ = run_training(
        tokenizer,
        src_ids,
        tgt_ids,
        epochs=12,
        batch_size=32,
        lr=3e-4,
        device=device,
    )
    print("loss: {:.4f} -> {:.4f}".format(losses[0], losses[-1]))

    pad_id = tokenizer.pad_token_id
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    i = 0
    lf = memorizar_um_par(model, src_ids, tgt_ids, i, criterion, device, pad_id, steps=600)
    print("depois de focar na frase 0, loss {:.4f}".format(lf))

    print("teste overfit (frase do treino)")
    pred, _ = greedy_translate(model, tokenizer, src_ids[i], device)
    print("EN:", ens[i][:100])
    print("DE ref:", des[i][:100])
    print("DE modelo:", pred[:100])


if __name__ == "__main__":
    main()
