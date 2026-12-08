"""Bounded Nano reference experiment on verified token shards."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from .gpt import GPT, Config, loss
from .shards import ShardDataset, TrainingSampler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("run", type=Path, help="new output directory")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with ShardDataset.open(args.shards) as data:
        args.run.mkdir(parents=True, exist_ok=False)
        model = GPT(Config(data.manifest.tokenizer.vocab_size))
        sampler = TrainingSampler(data, "train", 32, 42)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
        start = perf_counter()
        for step in range(16):
            x, y = map(torch.LongTensor, sampler.next_batch(4))
            optimizer.zero_grad()
            objective = loss(model, x, y)
            objective.backward()
            optimizer.step()
            if step in (0, 15):
                print(f"step {step + 1} train loss {objective.item():.6f}")
        print(f"training tokens/s {2048 / (perf_counter() - start):.1f}")
        model.eval()
        with torch.no_grad():
            x, y = map(torch.LongTensor, data.window("validation", 0, 0, 32))
            print(f"validation loss {loss(model, x[None], y[None]).item():.6f}")
        model.export(args.run / "model.safetensors")


if __name__ == "__main__":
    main()
