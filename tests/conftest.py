from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from relaycw import (
    DOSES,
    Enc,
    Probe,
    build_data,
    mean_z,
    measure,
    measure_controls,
    null_gate,
    select_heads,
    tiny_gpt_neox,
    unembed_mean,
)

SOURCE_DIR = Path(os.environ.get("RELAYCW_SOURCE", r"D:\genesis-research"))
SOURCE_MODULES = ("round12_confirm", "round17_pythia", "round18_dose", "round18c_specific")
CASES = [(True, "induction_w"), (True, "ioi"), (False, "induction_w"), (False, "ioi")]
N_VOCAB = 256
MAX_DIFFS: dict[str, float] = {}


def record_diff(name: str, value: float) -> float:
    MAX_DIFFS[name] = max(MAX_DIFFS.get(name, 0.0), float(value))
    return float(value)


def pytest_configure(config: pytest.Config) -> None:
    sys.dont_write_bytecode = True
    torch.set_num_threads(int(os.environ.get("RELAYCW_TEST_THREADS", "1")))
    if os.name == "nt":
        os.environ.setdefault("HF_HOME", r"D:\hf-cache")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--runslow", action="store_true", default=False, help="run tests that load pythia-160m")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow: pass --runslow to load EleutherAI/pythia-160m")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if not MAX_DIFFS:
        return
    terminalreporter.section("equivalence with the source: maximum absolute differences")
    width = max(len(k) for k in MAX_DIFFS)
    for name in sorted(MAX_DIFFS):
        terminalreporter.write_line(f"{name:<{width}}  {MAX_DIFFS[name]:.3e}")


@pytest.fixture(scope="session")
def source() -> SimpleNamespace:
    if not SOURCE_DIR.is_dir():
        pytest.skip(f"source folder {SOURCE_DIR} not found; set RELAYCW_SOURCE")
    if str(SOURCE_DIR) not in sys.path:
        sys.path.append(str(SOURCE_DIR))
    mods = {name: importlib.import_module(name) for name in SOURCE_MODULES}
    return SimpleNamespace(
        calib=mods["round12_confirm"],
        R=mods["round17_pythia"],
        Q=mods["round18_dose"],
        C=mods["round18c_specific"],
    )


@pytest.fixture(scope="session")
def tiny_data() -> dict[str, Any]:
    return build_data(Enc(None, n_vocab=N_VOCAB, bos=0), (130, 256))


@pytest.fixture(scope="session", params=CASES, ids=[f"{'parallel' if p else 'sequential'}-{t}" for p, t in CASES])
def case(request: pytest.FixtureRequest) -> tuple[bool, str]:
    return request.param


@pytest.fixture(scope="session")
def tiny_models() -> dict[bool, torch.nn.Module]:
    return {parallel: tiny_gpt_neox(parallel) for parallel in (True, False)}


@pytest.fixture(scope="session")
def library_run(case: tuple[bool, str], tiny_data: dict[str, Any], tiny_models: dict) -> dict[str, Any]:
    parallel, task = case
    model = tiny_models[parallel]
    split = tiny_data[task]
    with Probe(model) as probe:
        means = mean_z(probe, split["mu"])
        wmean = unembed_mean(probe.unembed, N_VOCAB)
        heads, e2 = select_heads(probe, task, split["sel"], means, wmean)
        doses = measure(probe, task, split["ev"], means, heads, wmean, doses=DOSES)
        controls = measure_controls(probe, task, split["ev"], means, heads, wmean)
        null = null_gate(probe, task, split["sel"], means, wmean)
    return dict(
        model=model,
        task=task,
        parallel=parallel,
        means=means,
        wmean=wmean,
        heads=heads,
        e2=e2,
        doses=doses,
        controls=controls,
        null=null,
    )


@pytest.fixture(scope="session")
def source_run(source: SimpleNamespace, library_run: dict[str, Any], tiny_data: dict[str, Any]) -> dict[str, Any]:
    R, Q, C = source.R, source.Q, source.C
    model, task = library_run["model"], library_run["task"]
    split = tiny_data[task]
    dev = torch.device("cpu")
    out: dict[str, Any] = {}
    with torch.no_grad():
        probe = R.Probe(model)
        try:
            wm = probe.WU[:N_VOCAB].mean(0)
            mz = R.mean_z_by_key(probe, split["mu"], dev)
            top, _, info = R.select(task, probe, split["sel"], mz, dev, probe.WU, wm)
            heads = [tuple(h) for h in top]
            xs, book, _ = R.measure(task, probe, split["ev"], mz, dev, probe.WU, wm, [[h] for h in heads])
            out["r17"] = dict(
                mz=mz,
                heads=heads,
                e2=np.array(info["e2"]),
                xs=xs,
                book=book,
                rows=[R.head_row(x, [h], b) for x, h, b in zip(xs, heads, book, strict=True)],
                null=R.null_gate(task, probe, split["sel"], mz, dev, probe.WU, wm),
            )
        finally:
            probe.close()
        probe = Q.DoseProbe(model)
        try:
            xs, book, zero, lin_d = Q.measure_dose(
                task, probe, split["ev"], mz, dev, probe.WU, wm, [[h] for h in heads]
            )
            out["r18"] = dict(xs=xs, book=book, zero=zero, lin_d=lin_d)
        finally:
            probe.close()
        probe = C.PerturbProbe(model)
        try:
            xs, book, zero, lin_d, nerr, scale = C.measure_specific(
                task, probe, split["ev"], mz, dev, probe.WU, wm, heads
            )
            out["r18c"] = dict(
                xs=xs,
                book=book,
                nerr=nerr,
                scale=scale,
                rows=C.head_rows(xs, heads, scale),
            )
        finally:
            probe.close()
    return out
