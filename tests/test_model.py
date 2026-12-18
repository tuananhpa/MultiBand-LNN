"""The architecture does what the ablation names say it does."""
import pytest
import torch

from mbda import config as C
from mbda.liquid import BiRNN, CfC, band_edges
from mbda.model import MBDALiquidUNet

SMALL = ["model.base_ch=4", "audio.n_freq=256", "audio.n_fft=512", "model.bottleneck.hidden=16",
         "model.bottleneck.dim=16", "model.bottleneck.backbone=16", "model.bottleneck.bands.n=8"]


def net(exp, *sets):
    torch.manual_seed(0)
    return MBDALiquidUNet(C.load_exp(exp, SMALL + list(sets)))


@pytest.mark.parametrize("exp", list(C.list_exps()))
def test_every_experiment_trains(exp):
    m = net(exp)
    x = torch.rand(2, 2 if C.load_exp(exp)["model"]["ifeat"] else 1, 256, 64)
    y = m(x)
    assert y.shape == (2, 4, 1, 256, 64) and 0 <= y.min() and y.max() <= 1
    y.square().mean().backward()
    # the concat / freq branches etc. must all be wired in: no parameter without a gradient
    dead = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert not dead


def test_stereo():
    assert net("mbda_cond", "audio.channels=2")(torch.rand(1, 2, 256, 32)).shape == (1, 4, 2, 256, 32)


def test_cfc_equals_ncps():
    ncps = pytest.importorskip("ncps.torch")
    ref, own = ncps.CfC(6, 5, batch_first=True, backbone_units=7), CfC(6, 5, 7)
    c = ref.rnn_cell
    heads = (c.ff1, c.ff2, c.time_a, c.time_b)
    own.w_in.data[0], own.b_in.data[0, 0] = c.backbone[0].weight.T.detach(), c.backbone[0].bias.detach()
    own.w_out.data[0] = torch.cat([m.weight for m in heads]).T.detach()
    own.b_out.data[0, 0] = torch.cat([m.bias for m in heads]).detach()
    x = torch.randn(3, 11, 6)
    assert torch.allclose(ref(x)[0], own(x[None])[0][0], atol=1e-6)


def test_tau_changes_the_dynamics_and_starts_at_tau0():
    x, lt = torch.randn(1, 4, 9, 6), torch.linspace(-1, 1, 4)[:, None]
    m = CfC(6, 5, 7, tau="liquid")
    y0, tau = m(x, lt)
    assert torch.allclose(tau[0], lt.expand(-1, 9))               # zero-init: exactly tau0
    assert not torch.allclose(y0, m(x, torch.zeros_like(lt))[0])
    torch.nn.init.normal_(m.w_tau)
    tau = m(x, lt)[1][0]
    assert tau.std(1).min() > 0 and ((tau - lt).abs() <= m.tau_range).all()


def test_birnn_backward_direction_is_aligned():
    m = BiRNN("cfc", 3, 4, 5)
    x = torch.randn(1, 10, 3)
    z = x.clone()
    z[:, 7] += 1                                               # the backward half sees it up to step 7, not after
    d = (m(x)[0] - m(z)[0]).abs()[0] > 1e-7
    assert d[:8, 4:].any(1).all() and not d[8:, 4:].any()
    assert not d[:7, :4].any() and d[7:, :4].any(1).all()


@pytest.mark.parametrize("scale", ["erb", "uniform", "none"])
def test_band_edges_cover_every_bin_once(scale):
    for n, bins in ((16, 64), (64, 64), (1, 64), (5, 8)):
        e = band_edges(scale, n, bins, 22050)
        assert e[0] == 0 and e[-1] == bins and all(b > a for a, b in zip(e, e[1:]))
        assert len(e) == (bins if scale == "none" else n) + 1


def test_band_split_keeps_bands_apart_and_axes_do_what_they_say():
    """Change one time-frequency cell of the bottleneck and see where the output moves."""
    def moved(exp):
        b = net(exp).bottleneck.eval()
        x = torch.randn(1, 64, 16, 8)
        z = x.clone()
        z[:, :, 9, 3] += 1
        return (b(x) - b(z)).abs().sum(1)[0] > 1e-6            # (F, T)
    t = moved("ab_time_only")
    f = moved("ab_freq_only")
    full = moved("mbda_4dec")
    edges = net("mbda_4dec").bottleneck.edges
    k = next(i for i in range(8) if edges[i] <= 9 < edges[i + 1])
    band = torch.zeros(16, dtype=torch.bool)
    band[edges[k]:edges[k + 1]] = True
    assert t[band].all() and not t[~band].any()                # time only: the whole band, every frame
    assert f[:, 3].all() and not f[:, [0, 1, 2, 4, 5, 6, 7]].any()  # freq only: every band, that frame
    assert full.all()


def test_conditioned_decoder_uses_the_condition():
    m = net("mbda_cond").eval()
    x = torch.rand(1, 1, 256, 32)
    assert torch.allclose(m(x)[:, 0], m(x)[:, 1])              # FiLM starts as the identity ...
    torch.nn.init.normal_(m.decoder.film[-1].proj.weight)
    assert not torch.allclose(m(x)[:, 0], m(x)[:, 1])          # ... and separates the sources once trained


def test_softmax_masks_sum_to_one():
    y = net("ab_softmax_mask")(torch.rand(1, 1, 256, 32))
    assert torch.allclose(y.sum(1), torch.ones_like(y[:, 0]), atol=1e-5)
