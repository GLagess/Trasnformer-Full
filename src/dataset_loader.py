from datasets import Dataset, load_dataset


def load_multi30k_subset(n=1000, split="train"):
    try:
        ds = load_dataset("bentrevett/multi30k", split=split)
        if len(ds) > n:
            ds = ds.select(range(n))
        return ds
    except Exception:
        ens = [
            "A man walks in the park.",
            "The cat sleeps on the sofa.",
            "Two children play football.",
        ] * ((n // 3) + 1)
        des = [
            "Ein Mann geht im Park spazieren.",
            "Die Katze schlaf auf dem Sofa.",
            "Zwei Kinder spielen Fussball.",
        ] * ((n // 3) + 1)
        return Dataset.from_dict({"en": ens[:n], "de": des[:n]})
