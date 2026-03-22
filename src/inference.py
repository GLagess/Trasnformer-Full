import torch
import torch.nn as nn

from .tokenization import EOS_TOKEN, START_TOKEN


def greedy_translate(model, tokenizer, src_ids, device, max_len=80):
    model.eval()
    pad_id = tokenizer.pad_token_id
    start_id = tokenizer.convert_tokens_to_ids(START_TOKEN)
    eos_id = tokenizer.convert_tokens_to_ids(EOS_TOKEN)

    src_ids = src_ids.unsqueeze(0).to(device)
    src_pad = src_ids == pad_id

    generated = [start_id]
    with torch.no_grad():
        for _ in range(max_len):
            tgt_tensor = torch.tensor([generated], dtype=torch.long, device=device)
            tgt_pad = tgt_tensor == pad_id
            sz = tgt_tensor.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(sz).to(device)
            logits = model(src_ids, tgt_tensor, src_pad, tgt_pad, tgt_mask)
            next_id = int(logits[0, -1].argmax().item())
            generated.append(next_id)
            if next_id == eos_id:
                break
    text = tokenizer.decode(
        generated[1:-1] if generated[-1] == eos_id else generated[1:],
        skip_special_tokens=True,
    )
    return text.strip(), generated
