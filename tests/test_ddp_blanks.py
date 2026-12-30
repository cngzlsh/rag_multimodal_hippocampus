"""Checks for the DDP blanks. They run on the CPU with two real processes where that matters."""
import os
import re
import socket
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402


def _worker(rank, check, port, extra):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE="2", MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
    check(rank, *extra)
    if dist.is_initialized():
        dist.destroy_process_group()


def run_two_processes(check, *extra):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    mp.spawn(_worker, args=(check, port, extra), nprocs=2)


def _check_setup(rank):
    from train_ddp import setup_distributed

    got_rank, world_size, device = setup_distributed(use_cpu=True)
    assert (got_rank, world_size, torch.device(device).type) == (rank, 2, "cpu")
    assert dist.get_backend() == "gloo"


def test_blank_12_setup_distributed():
    run_two_processes(_check_setup)


def test_blank_13_make_loader():
    from train_ddp import make_loader

    def epoch(rank, train, number=0, n=16):
        loader, sampler = make_loader(list(range(n)), 2, rank, 2, list, train)
        sampler.set_epoch(number)
        return [x for batch in loader for x in batch]

    a, b = epoch(0, True), epoch(1, True)
    assert sorted(a + b) == list(range(16)), "together the processes cover the data exactly once"
    assert a != sorted(a), "shuffle when training"
    assert epoch(0, True, number=1) != a, "a new order each epoch"
    assert epoch(0, False) == list(range(0, 16, 2)), "no shuffling for validation"
    assert len(epoch(0, True, n=18)) == 8, "drop the incomplete batch when training"
    assert len(epoch(0, False, n=18)) == 9, "keep it for validation"


def _check_wrap(rank):
    from torch.nn.parallel import DistributedDataParallel

    from train_ddp import wrap_model

    dist.init_process_group("gloo")
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    wrapped = wrap_model(model, torch.device("cpu"))
    assert isinstance(wrapped, DistributedDataParallel)
    wrapped(torch.tensor([[1.0 + 2.0 * rank]])).sum().backward()  # local gradients are 1 and 3
    assert wrapped.module.weight.grad.item() == 2.0


def test_blank_14_wrap_model():
    run_two_processes(_check_wrap)


def test_blank_15_backward_accumulated():
    from train_ddp import backward_accumulated

    weight = torch.nn.Parameter(torch.tensor(1.0))
    state = {"no_sync": False}
    forwards = []

    class NoSync:
        def __enter__(self):
            state["no_sync"] = True

        def __exit__(self, *exc):
            state["no_sync"] = False

    class Model:
        def __call__(self, x):
            forwards.append("local" if state["no_sync"] else "sync")
            return SimpleNamespace(loss=weight * x)

        def no_sync(self):
            return NoSync()

    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loss = backward_accumulated(Model(), [{"x": 1.0}, {"x": 2.0}, {"x": 6.0}], scaler, nullcontext)
    assert forwards == ["local", "local", "sync"], "synchronise on the last micro-batch only"
    assert weight.grad.item() == pytest.approx(3.0), "average the gradients, do not sum them"
    assert float(loss) == pytest.approx(3.0) and not loss.requires_grad


def _check_mean(rank):
    from train_ddp import global_mean

    dist.init_process_group("gloo")
    # rank 0: 10 tokens with total loss 10. rank 1: 30 tokens with total loss 90.
    got = global_mean([10.0, 90.0][rank], [10, 30][rank], torch.device("cpu"))
    assert float(got) == pytest.approx(2.5)


def test_blank_16_global_mean():
    run_two_processes(_check_mean)


def _check_save(rank, folder):
    from train_ddp import save_adapter

    dist.init_process_group("gloo")

    def save_pretrained(path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / f"saved_by_{rank}").touch()

    save_adapter(SimpleNamespace(module=SimpleNamespace(save_pretrained=save_pretrained)), Path(folder) / "adapter", rank)
    assert (Path(folder) / "adapter" / "saved_by_0").exists(), "wait until the file is written"


def test_blank_17_save_adapter(tmp_path):
    run_two_processes(_check_save, str(tmp_path))
    assert [p.name for p in (tmp_path / "adapter").iterdir()] == ["saved_by_0"], "only one process writes"


def test_blank_18_and_19_sbatch():
    text = (Path(__file__).resolve().parent.parent / "slurm" / "train_ddp.sbatch").read_text()
    if "BLANK 19: write" in text:
        pytest.skip("BLANK 18 and 19: slurm/train_ddp.sbatch")
    header = text.split("set -euo pipefail")[0]
    for option in (r"nodes=1", r"ntasks=1", r"gres=gpu:(?:\w+:)?2(?:,\S+)?"):
        assert re.search(rf"^#SBATCH --{option}\s*(?:#.*)?$", header, re.M), option
    launch = [line for line in text.replace("\\\n", " ").splitlines() if re.match(r"\s*(?:srun\s+)?torchrun\b", line)]
    assert launch and "--standalone" in launch[0] and '"$@"' in launch[0]
    assert re.search(r"--nproc[-_]per[-_]node[= ](?:2|gpu|\"?\$)", launch[0])
