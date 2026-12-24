# Fizgig · MOSS-Image Edit

This repository is a complete **Fizgig 9.8.9** source tree with **reference-conditioned MOSS-Image edit training** applied. Train a LoRA from before/after pairs; the caption on the edited image is the instruction ("make it dusk", "turn the jacket red").

Base: upstream tag [`v9.8.9`](https://github.com/shootthesound/Fizgig/releases/tag/v9.8.9), commit [`880ae79`](https://github.com/shootthesound/Fizgig/commit/880ae7994c06fa5edfd6401859f5ae8a1feee5d1). The standalone `git am` patch is [`patches/0001-Add-MOSS-Image-edit-training.patch`](patches/0001-Add-MOSS-Image-edit-training.patch).

> **Official fork build (experimental edit extension).** This is the official fork of Fizgig, not an upstream Fizgig release.
>
> **License:** the combined tree is **GPL-3.0**, because the edit implementation adapts [Chenkin-x/Moss-Image-Edit](https://github.com/Chenkin-x/Moss-Image-Edit) (GPL-3.0) to Fizgig's DiT/driver code. Fizgig itself is Apache-2.0; see [NOTICE](NOTICE) and [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).

## How it works

MOSS-Image's released Base checkpoint is text-to-image only, but its RoPE keeps a reference-index axis. The patch adds the reference-conditioned path from Moss-Image-Edit without changing the text-to-image forward:

- The before-image is a VAE latent (`[1, 128, h, w]`); the Qwen text encoder never sees it.
- The DiT runs a joint token stream `[text, reference, target]`.
- The reference tokens run at `t = 0` and attend only each other.
- Text and target tokens run at the sampling timestep and attend all three streams.
- At inference the reference branch is prefilled once per render (`prepare_reference_cache`) and its K/V are reused by every step and by both CFG branches.
- During training the reference branch stays in the autograd graph, so the LoRA learns through it.

## Training

1. **Dataset.** Use Image Prep's **Edit pairs** card. Each pair is an original and its edited version with the same crop and shape. The caption on the edited image is the instruction. About 40 pairs (20 minimum); source photos 1 MP or larger (Fizgig resizes).
2. **Preset.** Pick **MOSS-Image Edit (rank 16, 0.25 MP) — fits 12 GB** to start, or **MOSS-Image Edit Strong (rank 32, 0.5 MP)** for harder edits when VRAM allows. Both run 20 epochs and save every epoch.
3. **Pick the epoch.** Edit pairs converge much faster than likeness LoRAs; scrub epochs in LoRA Royale and judge on previews.

## Limitations

- **One reference per pair** (`edit_references=1`); the reference is the pair's original, at the target's crop and shape.
- **Batch 1** for edit training.
- The released checkpoint is text-to-image only; this is an architectural extension, not a supported MOSS-Image mode. Results are experimental — start at 0.25 MP.
- `torch.compile` is turned off for edit runs: the reference stream is eager.
- Previews and the workbench cache the reference K/V **once per render**; the cache is rebuilt after a LoRA update. The activation ("Reuse unchanged blocks") cache is bypassed for edit renders.

## Apply to upstream

To apply the patch to a clean Fizgig checkout:

```bash
git clone https://github.com/shootthesound/Fizgig.git
cd Fizgig
git checkout v9.8.9
git am /path/to/patches/0001-Add-MOSS-Image-edit-training.patch
```

## Tests

```bash
python -m pytest checks/test_moss_edit.py -q
```

13 tests cover the reference gradient, cached vs. uncached equivalence, timestep independence, CFG cache sharing, block-swap hooks, the compile wrapper, driver/sampling end-to-end, loss masks and the presets.

At the base revision on the development machine: `13 passed`.

## Key files

| Path | What |
|---|---|
| `patches/0001-Add-MOSS-Image-edit-training.patch` | git-am patch against Fizgig `v9.8.9` |
| `src/fizgig/moss_image/model.py` | reference branch, `forward_edit`, K/V cache |
| `src/fizgig/moss_image/driver.py` | training/generate paths for `refs` |
| `src/fizgig/moss_image/sampling.py` | one prefill per render, shared by CFG |
| `src/fizgig/families/moss_image.py` | edit presets and family flags |
| `src/fizgig/families/train.py` | compile off for edit runs |
| `src/fizgig/families/workbench.py` | activation cache off for edit renders |
| `src/fizgig/families/description.py` | `edit_compiles` flag |
| `docs/MOSS_IMAGE.md` | updated MOSS-Image guide |
| `checks/test_moss_edit.py` | 13 tests |

## Credits

- [Fizgig](https://github.com/shootthesound/Fizgig) by Peter Neill (`shootthesound`), Apache-2.0.
- [Chenkin-x/Moss-Image-Edit](https://github.com/Chenkin-x/Moss-Image-Edit), GPL-3.0 — the reference-conditioned architecture this patch adapts.
- [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) by OpenMOSS, Apache-2.0.
