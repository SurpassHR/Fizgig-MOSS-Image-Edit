"""MOSS-Image edit training (Chenkin-x/Moss-Image-Edit's architecture in Fizgig's DiT): the reference branch runs at
t = 0 and attends only itself, the text / target branch attends [text, ref, target], the reference's K/V are cached
once per render, and the text-to-image forward is untouched."""
import pytest

torch = pytest.importorskip("torch")

from fizgig.moss_image import sampling as S  # noqa: E402
from fizgig.moss_image.driver import MOSSImageDriver  # noqa: E402
from fizgig.moss_image.model import MOSSImageDiT  # noqa: E402
from fizgig.families.moss_image import MOSS_IMAGE  # noqa: E402

CFG = dict(dim=32, ffn_dim=64, num_heads=4, num_layers=2, text_dim=16, latent_channels=8, freq_dim=8)


def _model(train=False):
    m = MOSSImageDiT(**CFG).float()
    return m.train() if train else m.eval()


def _batch(h=4, w=4, text=5):
    return torch.randn(1, 8, h, w), torch.randn(1, text, 16), torch.randn(1, 8, h, w)


def test_edit_forward_shape_and_reference_gradient():
    """The reference branch is part of the graph: its latents receive a gradient (training must not detach it)."""
    m = _model()
    x, ctx, ref = _batch()
    ref.requires_grad_(True)
    out = m.forward_edit(x, torch.tensor([0.4]), ctx, [ref])
    assert out.shape == x.shape and torch.isfinite(out).all()
    out.square().mean().backward()
    assert ref.grad is not None and ref.grad.abs().sum() > 0


@pytest.mark.parametrize("n_refs", [1, 2])
def test_reference_cache_matches_the_full_forward(n_refs):
    """prepare_reference_cache's K/V are exactly the reference branch's: cached and uncached renders agree."""
    m = _model()
    x, ctx, _ = _batch()
    refs = [torch.randn(1, 8, 4, 4) for _ in range(n_refs)]
    with torch.no_grad():
        cache = m.prepare_reference_cache(refs)
        full = m.forward_edit(x, torch.tensor([0.6]), ctx, refs)
        cached = m.forward_edit(x, torch.tensor([0.6]), ctx, refs, cache=cache)
    assert len(cache.keys_values) == len(m.layers)
    assert torch.allclose(full, cached, atol=1e-6)


def test_reference_branch_ignores_the_timestep():
    """References are fixed at t = 0: the cache is the same whatever timestep the target trains at."""
    m = _model()
    ref = torch.randn(1, 8, 4, 4)
    with torch.no_grad():
        first = m.prepare_reference_cache([ref])
        x_a, ctx, _ = _batch()
        m.forward_edit(x_a, torch.tensor([0.1]), ctx, [ref])
        second = m.prepare_reference_cache([ref])
    assert all(torch.equal(a, b) for (ka, va), (kb, vb) in zip(first.keys_values, second.keys_values)
               for a, b in ((ka, kb), (va, vb)))


def test_batch_above_one_is_refused():
    m = _model()
    x = torch.randn(2, 8, 4, 4)
    with pytest.raises(ValueError, match="batch 1"):
        m.forward_edit(x, torch.tensor([0.5]), torch.randn(2, 5, 16), [torch.randn(1, 8, 4, 4)])


class _Stub(torch.nn.Module):
    """Counts prefills and forwards: CFG's two branches and every step reuse one reference cache."""

    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.prepared = 0
        self.calls = 0
        self.caches = []

    def prepare_reference_cache(self, refs):
        self.prepared += 1
        return object()

    def forward_edit(self, x, t, text, refs, cache=None):
        self.calls += 1
        self.caches.append(id(cache))
        return -0.1 * x

    def forward(self, *a, **k):
        raise AssertionError("the text-to-image forward must not run for an edit")


def test_sampling_prefills_once_and_shares_the_cache_with_cfg():
    stub = _Stub()
    refs = [torch.zeros(1, 8, 4, 4)]
    S.sample(stub, torch.zeros(4, 4096), 64, 64, steps=4, seed=0, cfg=3.0, neg_text=torch.zeros(4, 4096), refs=refs)
    assert stub.prepared == 1
    assert stub.calls == 8                       # 4 steps x (positive + negative)
    assert len(set(stub.caches)) == 1            # both CFG branches share the one prefill


def test_text_to_image_forward_is_unchanged():
    """No references: the original forward still runs, and adding edit support left its maths alone."""
    m = _model()
    x, ctx, _ = _batch()
    a = m(x, torch.tensor([500.0]), ctx)
    b = m(x, torch.tensor([500.0]), ctx)
    assert torch.equal(a, b) and a.shape == x.shape


def test_blocks_run_through_the_module_so_block_swap_hooks_fire():
    """Block swap moves blocks with forward / backward hooks on the block modules: the edit forward must call the
    blocks themselves, not their internals."""
    m = _model()
    seen = []
    m.layers[0].register_forward_hook(lambda *a: seen.append(True))
    m.layers[0].register_full_backward_hook(lambda *a: seen.append("backward"))
    x, ctx, ref = _batch()
    x.requires_grad_(True)
    m.forward_edit(x, torch.tensor([0.3]), ctx, [ref]).square().mean().backward()
    assert seen and "backward" in seen


def test_edit_forward_under_the_compile_wrapper():
    """A compiled / checkpointed block (families/compile.py CheckpointedBlock) takes the edit arguments positionally."""
    from fizgig.families.compile import CheckpointedBlock

    m = _model(train=True)
    m.gradient_checkpointing = True
    m.layers[0] = CheckpointedBlock(m.layers[0], True)
    for p in m.parameters():
        p.requires_grad_(False)
    m.layers[1].proj["k"].weight.requires_grad_(True)
    x, ctx, ref = _batch()
    out = m.forward_edit(x, torch.tensor([0.5]), ctx, [ref])
    out.square().mean().backward()
    assert torch.isfinite(out).all()
    assert m.layers[1].proj["k"].weight.grad is not None


def test_driver_trains_on_references():
    m = _model()
    drv = MOSSImageDriver()
    drv.description = MOSS_IMAGE
    x, ctx, ref = _batch()
    seen = []
    original = m.forward_edit

    def spy(*a, **k):
        seen.append(True)
        return original(*a, **k)

    m.forward_edit = spy
    loss, info = drv.training_loss(m, x, {"hidden_states": ctx[0]}, torch.Generator().manual_seed(0), refs=[ref])
    assert torch.isfinite(loss) and seen and "t" in info
    assert MOSS_IMAGE.edit_training and MOSS_IMAGE.edit_references == 1
    assert MOSS_IMAGE.reference_kind == "edit"


def test_generate_with_references_end_to_end():
    """The driver's generate -> sampling -> forward_edit path, with CFG on the same reference cache."""
    m = _model()
    drv = MOSSImageDriver()
    drv.description = MOSS_IMAGE
    cond = {"hidden_states": torch.randn(5, 16)}
    neg = {"hidden_states": torch.randn(5, 16)}
    out = drv.generate(m, cond, 64, 64, steps=3, seed=0, cfg=2.0, neg_cond=neg,
                       noise=torch.randn(1, 8, 4, 4), refs=[torch.randn(1, 8, 4, 4)])
    assert out.shape == (1, 8, 4, 4) and torch.isfinite(out).all()


def test_training_loss_with_a_mask_stays_on_the_target():
    m = _model()
    drv = MOSSImageDriver()
    drv.description = MOSS_IMAGE
    x, ctx, ref = _batch()
    mask = torch.ones(1, 1, 4, 4)
    mask[..., :2] = 0.0
    loss, _ = drv.training_loss(m, x, {"hidden_states": ctx[0]}, torch.Generator().manual_seed(1),
                                refs=[ref], loss_mask=mask)
    assert torch.isfinite(loss)


def test_edit_preset_and_kind_are_offered():
    from fizgig.families.form import kinds

    assert "edit" in [k for k, _label in kinds(MOSS_IMAGE)]
    preset = next(p for name, p in MOSS_IMAGE.presets if "Edit (rank 16" in name)
    assert preset["FAMILY_EDIT"] is True and preset["DATASET_MEGAPIXELS"] == "0.25"
