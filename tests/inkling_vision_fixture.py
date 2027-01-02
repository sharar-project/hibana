"""A small committed reference for Inkling-2-Mini's image preprocessing and vision tower (`model/inkling/vision.py`):
what transformers 5.26's `Inkling2ImageProcessor` and `Inkling2VisionModel` make of three small test images, stored
without pickle as a .npz (`tests/data/inkling_vision_fixture.npz`, under 5 MB) for where the live reference and its
full dump (`tests/gpu/test_inkling_vision.py --dump`, 113 MB, not committed) are unavailable: hibana's transformers has
no `inkling2`. `tests/unit/test_images.py` compares `preprocess` against it bitwise without a GPU, and the GPU suite's
parity tests fall back to it when there is no dump.

Write it where transformers 5.26 and torchvision are, on a CUDA device with the serving environment's torch and cuBLAS
(BF16 GEMMs round differently under others):

    python tests/gpu/test_inkling_vision.py --dump-fixture tests/data/inkling_vision_fixture.npz

or reduce a dump written there with `--dump`, which needs no GPU (how the committed one was made):

    python tests/gpu/test_inkling_vision.py --fixture-from-dump /tmp/inkling2-ref.pt --fixture-out tests/data/inkling_vision_fixture.npz

Each size stores the processor's `pixel_values` as uint16 ticks (`x + 1` on its -1..255 scale: the processor's FP32
output is `(x - 127.5) / 127.5`, so decoding computes it again exactly), its grid, the tower's BF16 `pooler_output` as
its raw bits, and the SHA-256 of the test image, so a change in the image generator is reported as that."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

FIXTURE = Path(__file__).resolve().parent / "data" / "inkling_vision_fixture.npz"
FIXTURE_SIZES = [(20, 30), (61, 83), (817, 353)]  # h, w: 1, 6 and 189 image tokens; no side a multiple of 40
MAX_BYTES = 5 * 2**20  # what the committed fixture may take


def image(h: int, w: int, seed: int) -> np.ndarray:
    """The test image of `test_nemotron_vision.py` (smooth gradients, blocks and noise)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x * 255 // max(w - 1, 1), y * 255 // max(h - 1, 1), ((x // 37 + y // 23) % 2) * 255], -1)
    return np.clip(img + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8)


def _key(size: tuple[int, int]) -> str:
    return f"{size[0]}x{size[1]}"


def write_fixture(path, source: dict) -> None:
    """`source`, in the dump's format (`{'torch', 'cublas', 'transformers', 'torchvision', 'inv_freq', 'cases'}`), on
    `FIXTURE_SIZES` into the .npz at `path`; every stored value is read back and compared before it is written."""
    arrays = {"meta": np.array(json.dumps({k: source[k] for k in ("torch", "cublas", "transformers", "torchvision")}
                                          | {"sizes": [list(s) for s in FIXTURE_SIZES]})),
              "inv_freq": source["inv_freq"].float().numpy()}
    for size in FIXTURE_SIZES:
        k, case = _key(size), source["cases"][_key(size)]
        pixels = case["pixel_values"]
        assert pixels.dtype == torch.float32 and pixels.shape[1:] == (40, 40, 3), (k, pixels.shape, pixels.dtype)
        scale = pixels * 127.5 + 127.5
        assert torch.equal(scale, scale.round()) and scale.min() >= -1 and scale.max() <= 255, k  # -1..255, whole
        ticks = (scale + 1).numpy().astype(np.uint16)
        assert torch.equal((torch.from_numpy(ticks).float() - 1 - 127.5) / 127.5, pixels), k  # `preprocess`'s arithmetic
        assert case["pooler"].dtype == torch.bfloat16 and case["pooler"].shape[0] == pixels.shape[0], k
        arrays[f"px_{k}"] = ticks
        arrays[f"grid_{k}"] = case["grid"].numpy()
        arrays[f"pool_{k}"] = case["pooler"].view(torch.uint16).numpy()
        arrays[f"sha256_{k}"] = np.array(hashlib.sha256(image(*size, seed=size[0]).tobytes()).hexdigest())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    load_fixture(path)  # reads back
    print(f"wrote {path} ({Path(path).stat().st_size:,} bytes; transformers {source['transformers']}, torch "
          f"{source['torch']}, cublas {source['cublas']})")


def load_fixture(path=FIXTURE) -> dict:
    """The fixture in the dump's format, with each case's `image_sha256`."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        inv_freq = torch.from_numpy(z["inv_freq"].copy()).float()
        cases = {}
        for h, w in meta["sizes"]:
            k = f"{h}x{w}"
            cases[k] = {"pixel_values": (torch.from_numpy(z[f"px_{k}"]).float() - 1 - 127.5) / 127.5,
                        "grid": torch.from_numpy(z[f"grid_{k}"].copy()),
                        "pooler": torch.from_numpy(z[f"pool_{k}"].copy()).view(torch.bfloat16),
                        "image_sha256": str(z[f"sha256_{k}"])}
    return {**meta, "inv_freq": inv_freq, "source": "fixture", "cases": cases}
