from transformers import AutoTokenizer


START_TOKEN = "<START>"
EOS_TOKEN = "<EOS>"


def build_tokenizer():
    tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    special = {"additional_special_tokens": [START_TOKEN, EOS_TOKEN]}
    tok.add_special_tokens(special)
    if tok.pad_token is None:
        tok.pad_token = tok.unk_token
    return tok


def tokenize_batch_pairs(tokenizer, en_texts, de_texts, max_src_len=64, max_tgt_len=64):
    src_enc = tokenizer(
        list(en_texts),
        padding=True,
        truncation=True,
        max_length=max_src_len,
        return_tensors="pt",
    )
    tgt_strings = [START_TOKEN + " " + d + " " + EOS_TOKEN for d in de_texts]
    tgt_enc = tokenizer(
        tgt_strings,
        padding=True,
        truncation=True,
        max_length=max_tgt_len + 4,
        return_tensors="pt",
    )
    return src_enc, tgt_enc
