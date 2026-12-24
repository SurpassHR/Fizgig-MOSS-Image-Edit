"""Pairing and file names for multi-reference sample previews.

These helpers are deliberately free of model/UI imports so the pairing rules
and the ``_rNN_`` preview naming can be unit tested on their own.
"""

from __future__ import annotations
from typing import Iterable, Sequence

PAIRINGS = ("first_only", "one_to_one", "matrix")


def normalize_pairing(value: object) -> str:
    """A known pairing name; anything else keeps the legacy first-picture rule."""
    pairing = str(value or "first_only").strip().lower()
    return pairing if pairing in PAIRINGS else "first_only"


def legacy_reference(ref_paths: Sequence[str], pairing: object, has_reference_dir: bool) -> bool:
    """True when ``--sample_reference`` must keep its old meaning: every preview
    prompt edits the first picture, with any extra pictures riding along."""
    return bool(ref_paths) and not has_reference_dir and normalize_pairing(pairing) == "first_only"


def pair_references(ref_paths: Iterable[str], prompts: Iterable[str], pairing: object = "first_only",
                    max_outputs: int = 0) -> tuple[list[tuple[str | None, str]], int]:
    """Pair reference paths with prompt lines.

    Returns ``(pairs, produced)`` where ``produced`` is the count before the
    ``max_outputs`` cap (0 = uncapped). ``one_to_one`` walks both lists in order
    and stops at the shorter one; ``matrix`` is the cartesian product.
    """
    mode = normalize_pairing(pairing)
    refs = [str(path) for path in ref_paths]
    lines = [str(prompt) for prompt in prompts]
    if mode == "matrix":
        pairs: list[tuple[str | None, str]] = [(ref, prompt) for ref in refs for prompt in lines]
    elif mode == "one_to_one":
        pairs = list(zip(refs, lines))
    else:
        pairs = ([(refs[0], prompt) for prompt in lines] if refs
                 else [(None, prompt) for prompt in lines])
    produced = len(pairs)
    limit = max(0, int(max_outputs or 0))
    if limit and produced > limit:
        pairs = pairs[:limit]
    return pairs, produced


def reference_index(ref_paths: Sequence[str], ref: str | None) -> int:
    """The 1-based position of a reference in the folder, or 0 when there is none."""
    if not ref:
        return 0
    try:
        return list(ref_paths).index(ref) + 1
    except ValueError:
        return 0


def preview_filename(output_name: str, epoch: int, index: int, seed: int, timestamp: str,
                     ref_index: int = 0, strength: float | None = None) -> str:
    """The gallery's preview name, with ``_rNN_`` for a paired reference and
    ``_sNNN`` for a strength variant."""
    ref_tag = f"_r{ref_index:02d}" if ref_index else ""
    strength_tag = f"_s{int(round(strength * 100)):03d}" if strength is not None else ""
    return f"{output_name}_e{epoch:06d}{ref_tag}_{index:02d}_{timestamp}_{seed}{strength_tag}.png"


def resolve_preview_size(
    sizes: Sequence[tuple[int, int] | None] | None,
    index: int,
    default_width: int,
    default_height: int,
) -> tuple[int, int]:
    """Per-preview ``(width, height)`` when paired references keep their own aspect ratios."""
    if sizes and 0 <= index < len(sizes) and sizes[index]:
        width, height = sizes[index]
        if int(width) > 0 and int(height) > 0:
            return int(width), int(height)
    return int(default_width), int(default_height)
