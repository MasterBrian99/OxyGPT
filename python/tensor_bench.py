"""Single-thread PyTorch counterpart to the Rust matmul example."""

import resource
from time import perf_counter_ns

import torch


def matrix(r: int, c: int) -> torch.Tensor:
    return ((torch.arange(r * c, dtype=torch.float32) % 17 - 8) / 16).view(r, c)


def main() -> None:
    torch.set_num_threads(1)
    a, b = matrix(64, 128), matrix(128, 64)
    torch.testing.assert_close(a @ b, (a.double() @ b.double()).float(), atol=0, rtol=0)
    for _ in range(10):
        torch.mm(a, b)
    samples = []
    for _ in range(51):
        start = perf_counter_ns()
        torch.mm(a, b)
        samples.append(perf_counter_ns() - start)
    print("torch ns", samples)
    samples.sort()
    print("torch p10/50/90", samples[5], samples[25], samples[45])
    print("max RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    main()
