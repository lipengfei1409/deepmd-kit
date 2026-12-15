# SPDX-License-Identifier: LGPL-3.0-or-later
"""Run this file alone under mpirun with DP_DUSHMEM_TEST_LIB set to the built op library."""

import os

import pytest
import torch


@pytest.mark.skipif(
    not os.getenv("DP_DUSHMEM_TEST_LIB"), reason="requires an MPI job with DCUs"
)
def test_dushmem_border(capfd, monkeypatch) -> None:
    """Compare actual HIP swaps with the CPU MPI path on the same communicator."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, size = comm.rank, comm.size
    assert size >= 2 and size % 2 == 0
    assert torch.version.hip
    local = comm.Split_type(MPI.COMM_TYPE_SHARED, rank)
    torch.cuda.set_device(local.rank if torch.cuda.device_count() > 1 else 0)
    local.Free()
    torch.ops.load_library(os.environ["DP_DUSHMEM_TEST_LIB"])
    monkeypatch.setenv("DP_COMM_DEBUG", "1")

    def ints(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device="cpu")

    # Two owned rows. Forward the first pair of ghosts in a later swap,
    # then exercise a self copy, a one-way repeated owner and an empty swap.
    peer = rank ^ 1
    left, right = (rank - 1) % size, (rank + 1) % size
    indices = [
        ints([0, 1]),
        ints([2, 3]),
        ints([4]),
        ints([0, 0]) if rank % 2 == 0 else ints([]),
        ints([]),
    ]
    send = [t.numel() for t in indices]
    recv = [2, 2, 1, 2 * (rank % 2), 0]
    head = (
        torch.tensor([t.data_ptr() for t in indices], dtype=torch.int64),
        ints([right, right, rank, peer, peer]),
        ints([left, left, rank, peer, peer]),
        ints(send),
        ints(recv),
    )
    tail = (
        torch.tensor([MPI._handleof(comm)], dtype=torch.int64),
        ints([2]),
        ints([sum(recv)]),
    )

    def exchange(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = torch.ops.deepmd_export.border_op(*head, x.clone(), *tail)
        grad = torch.ops.deepmd_export.border_op_backward(*head, x.clone(), *tail)
        return out, grad

    # Grow the symmetric heap allocation past one kernel block, then reuse it
    # with a smaller row on a non-default PyTorch stream.
    with torch.cuda.stream(torch.cuda.Stream()):
        for dtype, width in [
            (torch.float32, 3),
            (torch.float64, 32769),
            (torch.float32, 7),
        ]:
            x = torch.arange((2 + sum(recv)) * width, dtype=dtype).reshape(-1, width)
            x += rank * 100
            expected = exchange(x)
            actual = exchange(x.cuda())
            for result, reference in zip(actual, expected, strict=True):
                torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)
    assert f"backend=dushmem rank={rank} pe={rank}" in capfd.readouterr().err
