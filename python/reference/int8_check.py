"""Compare Rust release probes and exported bytes with independent PyTorch results."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from .bundle import load_bundle
from .quant import quantize


@torch.no_grad()
def compare(source: Path, dest: Path) -> None:
    torch.set_num_threads(1)
    q = load_file(dest / "model.safetensors")
    for key, x in load_file(source / "model.safetensors").items():
        if x.ndim == 2:
            codes, scale = quantize(x)
            torch.testing.assert_close(q[key + ".scale"], scale, rtol=0, atol=0)
            torch.testing.assert_close(q[key], codes)
        else:
            torch.testing.assert_close(q[key], x, rtol=0, atol=0)
    probes = []
    for path in (source, dest):
        raw = subprocess.check_output(["target/release/examples/int8_probe", path])
        rust = torch.tensor(json.loads(raw))
        model, _ = load_bundle(path)
        py = model(torch.arange(1, 9)[None]).flatten()
        print(path, "max parity", float((rust - py).abs().max()))
        torch.testing.assert_close(rust, py, atol=2e-5, rtol=1e-5)
        probes.append(rust)
        file = path / "model.safetensors"
        with file.open("rb") as f:
            header = int.from_bytes(f.read(8), "little") + 8
        print(
            "file/header/bundle",
            file.stat().st_size,
            header,
            sum(p.stat().st_size for p in path.iterdir() if p.is_file()),
        )
    print("scales", sum(x.nbytes for k, x in q.items() if k.endswith(".scale")))
    print("max approximation", float((probes[0] - probes[1]).abs().max()))


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
