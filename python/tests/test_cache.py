import pytest
import torch

from python.reference.cache import Cache
from python.reference.gpt import GPT, Config
from python.reference.llama import Llama, LlamaConfig


@pytest.mark.parametrize("kv", [None, 4, 2])
@torch.inference_mode()
def test_cache(kv: int | None) -> None:
    torch.manual_seed(14)
    cfg = {
        "vocab_size": 31,
        "width": 32,
        "layers": 2,
        "heads": 4,
        "context": 12,
        "ffn": 64,
    }
    model = GPT(Config(**cfg)) if kv is None else Llama(LlamaConfig(**cfg, kv_heads=kv))
    cache = Cache(model, 2, 12)
    assert cache.storage.untyped_storage().nbytes() == 8 * 2 * 2 * 12 * (kv or 4) * 8
    peak = 0.0
    for chunks in [[1] * 12, [3, 2] + [1] * 7, [12]]:
        cache.reset()
        ids = torch.randint(31, (2, 12))
        for bad in [ids[:1], ids[:, :0], ids + 31]:
            with pytest.raises(ValueError):
                cache.append(bad)
        for size in chunks:
            start = cache.position
            end = start + size
            actual = cache.append(ids[:, start:end])
            expected = model(ids[:, :end])[:, start:]
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)
            peak = max(peak, (actual - expected).abs().max().item())
        with pytest.raises(ValueError):
            cache.append(ids[:, :1])
    print(kv, peak)
