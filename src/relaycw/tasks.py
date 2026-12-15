from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import torch

Chunk = dict[str, Any]

TASKS = ("induction_w", "ioi")
SPLITS = ("sel", "mu", "ev")
DATA_SEED = 17
HALF = 24
IND_RANGE = (1000, 20000)
N_IND = dict(sel=32, mu=128, ev=64)
N_IOI = dict(sel=8, mu=24, ev=24)
CHUNK = 32
WORD_RE = re.compile(r"^ [a-z]{3,}$")

NAMES = [
    "Mary",
    "John",
    "Tom",
    "James",
    "Dan",
    "Sid",
    "Martin",
    "Amy",
    "Paul",
    "Kate",
    "Mark",
    "Anna",
    "Sarah",
    "David",
    "Michael",
    "Lisa",
    "Laura",
    "Jack",
    "Peter",
    "Alice",
    "Bob",
    "Eric",
    "Steve",
    "Jane",
    "Emma",
    "Chris",
    "Alex",
    "Ryan",
    "Adam",
    "Ben",
    "Sam",
    "Rose",
    "Joe",
    "Mike",
    "Lucy",
    "Grace",
    "Henry",
    "George",
    "Frank",
    "Kevin",
]
PLACES = [
    "store",
    "garden",
    "restaurant",
    "school",
    "hospital",
    "office",
    "house",
    "station",
    "park",
    "beach",
    "bank",
    "church",
]
OBJECTS = [
    "ring",
    "kiss",
    "bone",
    "basketball",
    "computer",
    "necklace",
    "drink",
    "snack",
    "book",
    "ball",
    "flower",
    "pen",
]
BASE_TEMPLATES = [
    "Then, {X} and {Y} went to the {P}. {B} gave a {O} to",
    "Then, {X} and {Y} had a lot of fun at the {P}. {B} gave a {O} to",
    "When {X} and {Y} got a {O} at the {P}, {B} decided to give it to",
    "After {X} and {Y} went to the {P}, {B} gave a {O} to",
    "While {X} and {Y} were working at the {P}, {B} gave a {O} to",
    "Friends {X} and {Y} went to the {P}. {B} gave a {O} to",
]

IND_POS = np.arange(HALF + 1, 2 * HALF)
IND_POS_T = torch.as_tensor(IND_POS)


class Enc:
    def __init__(self, tok: Any = None, n_vocab: int | None = None, bos: int = 0) -> None:
        self.tok = tok
        self.vocab: dict[str, int] = {}
        self.bos = tok.eos_token_id if tok is not None else bos
        self.n_vocab = len(tok) if tok is not None else n_vocab

    def __call__(self, text: str) -> list[int]:
        if self.tok is not None:
            return list(self.tok(text, add_special_tokens=False)["input_ids"])
        return [self.vocab.setdefault(w, 10 + len(self.vocab)) for w in re.findall(r"\s?\w+|[^\w\s]", text)]


def single(enc: Enc, words: list[str]) -> list[str]:
    return [w for w in words if len(enc(" " + w)) == 1]


def induction_pool(enc: Enc, lo: int, hi: int) -> np.ndarray:
    if enc.tok is None:
        return np.arange(lo, hi)
    return np.array(
        [i for i in range(lo, hi) if WORD_RE.match(enc.tok.decode([i])) and enc(enc.tok.decode([i])) == [i]]
    )


def build_induction(rng: np.random.Generator, n: int, bos: int, pool: np.ndarray) -> list[Chunk]:
    a = pool[rng.integers(0, len(pool), size=(n, HALF))]
    ids = np.concatenate([np.full((n, 1), bos), a, a], 1)
    return [dict(key=0, ids=torch.tensor(ids, dtype=torch.long), cluster=np.arange(n))]


def templates() -> list[str]:
    out = []
    for t in BASE_TEMPLATES:
        out.append(t.replace("{X}", "{A}").replace("{Y}", "{B}"))
        out.append(t.replace("{X}", "{B}").replace("{Y}", "{A}"))
    return out


def build_ioi(
    rng: np.random.Generator, enc: Enc, names: list[str], places: list[str], objects: list[str], n_per: int
) -> list[Chunk]:
    groups = []
    for ti, tpl in enumerate(templates()):
        rows: list[list[int]] = []
        io: list[int] = []
        s: list[int] = []
        length = None
        tries = 0
        while len(rows) < n_per:
            tries += 1
            if tries > 100 * n_per:
                raise RuntimeError(f"template {ti} cannot reach fixed length")
            a, b = rng.choice(len(names), 2, replace=False)
            text = tpl.format(
                A=names[a], B=names[b], P=places[rng.integers(len(places))], O=objects[rng.integers(len(objects))]
            )
            ids = [enc.bos] + enc(text)
            if length is None:
                length = len(ids)
            if len(ids) != length:
                continue
            rows.append(ids)
            io.append(enc(" " + names[a])[0])
            s.append(enc(" " + names[b])[0])
        groups.append(
            dict(
                key=ti,
                ids=torch.tensor(rows, dtype=torch.long),
                io=torch.tensor(io, dtype=torch.long),
                s=torch.tensor(s, dtype=torch.long),
            )
        )
    return groups


def chunked(groups: list[Chunk], offset: int = 0) -> list[Chunk]:
    out = []
    for g in groups:
        n = g["ids"].shape[0]
        for i in range(0, n, CHUNK):
            c = {k: (v[i : i + CHUNK] if k != "key" else v) for k, v in g.items()}
            c["cluster"] = np.arange(offset + i, offset + min(i + CHUNK, n))
            out.append(c)
        offset += n
    return out


def build_data(enc: Enc, ind_range: tuple[int, int] = IND_RANGE) -> dict[str, Any]:
    names = single(enc, NAMES)
    places = single(enc, PLACES)
    objects = single(enc, OBJECTS)
    pool = induction_pool(enc, *ind_range)
    data: dict[str, Any] = dict(
        names=names,
        places=places,
        objects=objects,
        pool_size=int(len(pool)),
        pool_sha256=hashlib.sha256(pool.astype(np.int64).tobytes()).hexdigest(),
    )
    for task in TASKS:
        data[task] = {}
        for si, split in enumerate(SPLITS):
            rng = np.random.default_rng([DATA_SEED, TASKS.index(task), si])
            if task == "induction_w":
                groups = build_induction(rng, N_IND[split], enc.bos, pool)
            else:
                groups = build_ioi(rng, enc, names, places, objects, N_IOI[split])
            data[task][split] = chunked(groups)
    total = hashlib.sha256()
    data["sha256_task"] = {}
    for task in TASKS:
        per_task = hashlib.sha256()
        for split in SPLITS:
            for c in data[task][split]:
                total.update(c["ids"].numpy().tobytes())
                per_task.update(c["ids"].numpy().tobytes())
        data["sha256_task"][task] = per_task.hexdigest()
    data["sha256"] = total.hexdigest()
    return data


def unembed_mean(unembed: torch.Tensor, n_vocab: int) -> torch.Tensor:
    return unembed[:n_vocab].mean(0)


def readout(task: str, c: Chunk, h: torch.Tensor, unembed: torch.Tensor, wmean: torch.Tensor | None) -> torch.Tensor:
    if task.startswith("induction"):
        tgt = c["ids"][:, IND_POS_T + 1].to(h.device)
        x = h[:, IND_POS_T.to(h.device)]
        return ((x * unembed[tgt]).sum(-1) - x @ wmean).reshape(-1)
    x = h[:, -1]
    return (x * (unembed[c["io"].to(h.device)] - unembed[c["s"].to(h.device)])).sum(-1)


def clusters(task: str, c: Chunk) -> np.ndarray:
    if task.startswith("induction"):
        return np.repeat(c["cluster"], len(IND_POS))
    return c["cluster"]
