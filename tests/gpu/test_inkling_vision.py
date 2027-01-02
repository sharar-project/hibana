"""Inkling-2-Mini's vision tower (`model/inkling/vision.py`) against transformers' `Inkling2ImageProcessor` and
`Inkling2VisionModel` (the same BF16 weights, sdpa attention): bitwise, in preprocessing and in embeddings.

hibana's environment has transformers 5.15, without `inkling2`, and no torchvision, so the reference is built
elsewhere: run this file as a script in an environment that has transformers 5.26 and torchvision with the serving
environment's torch and cuBLAS (BF16 GEMMs round differently under others), which writes the dump the tests compare
against:

    python tests/gpu/test_inkling_vision.py --dump /tmp/inkling2-ref.pt   # with transformers 5.26, torchvision
    HIBANA_RUN_GPU=1 uv run pytest tests/gpu/test_inkling_vision.py       # here

The reference is taken from, in order: a dump `HIBANA_INKLING_VISION_REF` names (default /tmp/inkling2-ref.pt), on
all eight sizes; else the committed three-size fixture (`tests/inkling_vision_fixture.py`, made from such a dump with
`--fixture-from-dump`, or live with `--dump-fixture`), on its sizes and skipped on the others; else the tests skip,
saying so. Where transformers has `inkling2` the live reference is compared as well. `HIBANA_INKLING_SNAPSHOT` names
the pinned snapshot (default: the Hugging Face cache's). Needs a CUDA device."""

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

if not __package__:  # run as a script (--dump and friends): the repository, for the fixture module
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.inkling_vision_fixture import FIXTURE, FIXTURE_SIZES, image, load_fixture, write_fixture  # noqa: E402

SIZES = [(512, 512), (1080, 1920), (1600, 400), (20, 30), (817, 353), (1520, 400), (61, 83), (2560, 1440)]  # h, w
REF = os.environ.get("HIBANA_INKLING_VISION_REF", "/tmp/inkling2-ref.pt")


def snapshot_dir():
    """The pinned snapshot: `HIBANA_INKLING_SNAPSHOT`, else where hibana (under pytest) or the HF cache (as a script)
    has it."""
    if os.environ.get("HIBANA_INKLING_SNAPSHOT"):
        return Path(os.environ["HIBANA_INKLING_SNAPSHOT"])
    if "hibana" in sys.modules or os.environ.get("HIBANA_RUN_GPU") == "1":
        from hibana.target import TARGETS
        try:
            return TARGETS["inkling"].snapshot_dir()
        except FileNotFoundError as exc:
            pytest.skip(str(exc))
    pattern = "~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*"
    matches = glob.glob(os.path.expanduser(pattern))
    if len(matches) != 1:
        raise SystemExit(f"the pinned Inkling-2-Mini snapshot is not under the HF cache (found {matches})")
    return Path(matches[0])


def build_reference(snap, device):
    """(transformers' processor, its vision tower in BF16 with the checkpoint's `model.visual.*` weights) from the
    snapshot's config and weights, renamed as its conversion mapping does."""
    from safetensors import safe_open
    from transformers.models.inkling2 import Inkling2VisionModel
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    cfg = json.loads((snap / "config.json").read_text())
    vc = dict(cfg["vision_config"])
    vc.pop("model_type", None)
    model = Inkling2VisionModel(Inkling2VisionConfig(**vc, attn_implementation="sdpa"))
    renames = [("backbone.embeddings.", "embeddings."),
               ("embeddings.position_embedding", "embeddings.position_embedding.weight"),
               ("backbone.ln_pre.", "pre_layernorm."), ("backbone.layers.", "layers."),
               ("proj_in.", "merger.linear_1."), ("proj_out.", "merger.linear_2."),
               (".ln_1.", ".layernorm_before."), (".ln_2.", ".layernorm_after."),
               (".mlp.c_fc.", ".mlp.fc1."), (".mlp.c_proj.", ".mlp.fc2."),
               (".ls_1.gamma", ".lambda_1"), (".ls_2.gamma", ".lambda_2")]
    path = next(snap.glob("model-*.safetensors"))  # the shard holding model.visual.*
    state = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for key in f.keys():
            if key.startswith("model.visual."):
                name = key[len("model.visual."):]
                for a, b in renames:
                    name = name.replace(a, b)
                state[name] = f.get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return Inkling2ImageProcessor(), model.to(device, torch.bfloat16).eval()


def reference_case(proc, model, rgb: np.ndarray):
    """The reference's processor output and tower embeddings (`pooler_output`) of one image."""
    from PIL import Image
    out = proc(images=Image.fromarray(rgb), return_tensors="pt")
    with torch.inference_mode():
        embeds = model(out["pixel_values"].to("cuda"), image_grid_thw=out["image_grid_thw"].to("cuda")).pooler_output
    return {"pixel_values": out["pixel_values"], "grid": out["image_grid_thw"], "pooler": embeds.cpu()}


def live_reference(sizes) -> dict:
    """The live reference on `sizes` (processor output and embeddings, with the environment's versions), in the dump's
    format."""
    from importlib.metadata import version
    proc, model = build_reference(snapshot_dir(), "cuda")
    dump = {"torch": str(torch.__version__), "cublas": version("nvidia-cublas"), "transformers": version("transformers"),
            "torchvision": version("torchvision"), "inv_freq": model.rotary_emb.inv_freq.float().cpu(),
            "cases": {}}
    for h, w in sizes:
        dump["cases"][f"{h}x{w}"] = reference_case(proc, model, image(h, w, seed=h))
        print(f"{h} x {w}: {tuple(dump['cases'][f'{h}x{w}']['pooler'].shape)}")
    return dump


def dump_reference(path: str) -> None:
    """The live reference on `SIZES` into the dump at `path`."""
    dump = live_reference(SIZES)
    torch.save(dump, path)
    print(f"wrote {path} (torch {dump['torch']}, cublas {dump['cublas']}, transformers {dump['transformers']})")


if __name__ == "__main__":
    def argument(flag: str) -> str:
        if flag not in sys.argv:
            return None
        try:
            return sys.argv[sys.argv.index(flag) + 1]
        except IndexError:
            raise SystemExit(f"{flag} needs a path") from None

    if argument("--dump"):
        dump_reference(argument("--dump"))
    elif argument("--dump-fixture"):  # the live reference on the fixture's sizes, committed
        write_fixture(argument("--dump-fixture"), live_reference(FIXTURE_SIZES))
    elif argument("--fixture-from-dump"):  # no GPU: the dump's fixture's sizes
        dump = torch.load(argument("--fixture-from-dump"), map_location="cpu")
        print(f"reducing a dump of torch {dump['torch']} / cuBLAS {dump['cublas']} / transformers {dump['transformers']}")
        write_fixture(argument("--fixture-out") or FIXTURE, dump)
    else:
        print(__doc__)


@pytest.fixture(scope="module")
def tower():
    """Hibana's tower for the pinned checkpoint, under the default pixel cap."""
    from hibana.model.inkling import vision
    from hibana.weights.safetensors import SnapshotWeights
    snap = snapshot_dir()
    cfg = json.loads((snap / "config.json").read_text())
    w = SnapshotWeights(snap)
    ours = vision.load(w, torch.device("cuda"), cfg, vision.MAX_PIXELS, log=None)
    w.close()
    yield ours
    del ours
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def reference():
    """The reference in the dump's format: the dump the reference environment wrote (`REF`), else the committed
    fixture (`tests/inkling_vision_fixture.py`) on its three sizes."""
    if os.path.isfile(REF):
        return torch.load(REF)
    if FIXTURE.is_file():
        return load_fixture()
    pytest.skip(f"no reference dump at {REF} and no fixture at {FIXTURE}: run this file with --dump where transformers "
                "5.26 is installed")


def case(reference, size):
    """The reference's case for one size, or a skip: the committed fixture has three of the eight."""
    if f"{size[0]}x{size[1]}" not in reference["cases"]:
        pytest.skip(f"{size[0]} x {size[1]} is not in the committed fixture: write a dump with --dump for every size")
    return reference["cases"][f"{size[0]}x{size[1]}"]


@pytest.mark.parametrize("size", SIZES)
def test_preprocess_matches_the_processor(tower, reference, size):
    """`preprocess` against the checkpoint's `Inkling2ImageProcessor`: bitwise, padding and normalization included."""
    h, w = size
    ref_case = case(reference, size)
    squares, rows, cols = tower.preprocess(image(h, w, seed=h))
    assert (rows, cols) == tuple(ref_case["grid"][0][1:].tolist()) and squares.dtype == torch.float32
    assert torch.equal(squares.reshape(-1), ref_case["pixel_values"].reshape(-1)), size


@pytest.mark.parametrize("size", SIZES)
def test_encoder_is_the_reference_in_bf16(tower, reference, size):
    """`encode` against `Inkling2VisionModel` on the same preprocessed pixels: bitwise, class token, rotary,
    LayerScale, 23 blocks and merger. The reference must come from the serving torch and cuBLAS: their BF16 GEMMs and
    LayerNorms round differently from other versions'."""
    from importlib.metadata import version
    if reference["torch"] != torch.__version__ or reference["cublas"] != version("nvidia-cublas"):
        pytest.skip(f"the dump was made with torch {reference['torch']} / cuBLAS {reference['cublas']}, this is "
                    f"{torch.__version__} / {version('nvidia-cublas')}: write it again with --dump here")
    h, w = size
    ref_case = case(reference, size)
    assert torch.equal(tower.inv_freq.cpu(), reference["inv_freq"])  # the reference's BF16 rotary frequencies
    with torch.inference_mode():
        got = tower.encode((ref_case["pixel_values"], *ref_case["grid"][0][1:].tolist()))
    assert got.shape == ref_case["pooler"].shape == (tower.tokens(w, h), tower.hidden)
    d = (got.float().cpu() - ref_case["pooler"].float()).abs().max().item()
    assert torch.equal(got.cpu(), ref_case["pooler"]), (size, d)


def test_encoder_is_the_live_reference(tower):
    """Where transformers has `inkling2`: the tower built here from the checkpoint, bitwise on each size."""
    pytest.importorskip("transformers.models.inkling2")
    pytest.importorskip("torchvision")
    proc, ref = build_reference(snapshot_dir(), "cuda")
    for h, w in SIZES:
        case = reference_case(proc, ref, image(h, w, seed=h))
        with torch.inference_mode():
            got = tower.encode(tower.preprocess(image(h, w, seed=h)))
        assert torch.equal(got.cpu(), case["pooler"]), (h, w)
    del ref
    torch.cuda.empty_cache()


@pytest.mark.parametrize("side, tokens", [(1280, 1024), (2560, 4096), (4096, 10609)])
def test_encode_cost(tower, side, tokens):
    """Time and device memory of one encode at 1k, 4k and the cap's 10,609 embeddings (a 4096 x 4096 image; printed;
    the memory must stay under `workspace_bytes`, which the executor's plan reserves)."""
    pixels = tower.preprocess(image(side, side, seed=tokens))
    tower.encode(pixels)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    started = time.perf_counter()
    out = tower.encode(pixels)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() - base - out.numel() * out.element_size()
    print(f"inkling: {out.shape[0]} embeddings in {seconds * 1e3:.0f} ms, workspace {peak / 2**20:.0f} MiB "
          f"(reserved {tower.workspace_bytes / 2**20:.0f} MiB)")
    assert out.shape[0] == tokens
    assert peak <= tower.workspace_bytes
