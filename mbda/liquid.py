"""Liquid bottleneck: CfC cell, bidirectional wrapper, band split and the Multi-band Dual-axis block.

Shapes: the U-Net bottleneck is (B, C, F, T); inside the block features are (B, K, T, N) = bands x frames x width.

Taken from lrf-research-mss (src/models/lrf.py) and adapted to a U-Net bottleneck:
    ErbScale      ERB-rate spacing of Glasberg & Moore (1990), there for the filterbank, here for the band edges
    LiquidTau     bounded log time constants around a physical init, log tau = log tau0 + range * tanh(W h), with W
                  starting at 0. There tau drives the resonators; here it drives the elapsed time of the CfC gate.
"""
import math

import torch
import torch.nn as nn


# --- CfC -------------------------------------------------------------------------------------------------------
class CfC(nn.Module):
    """`dirs` independent closed-form continuous-time RNNs (Hasani et al. 2022), the `default` mode of ncps.torch.CfC:

        b = 1.7159 tanh(0.666 W [x, h]);  g = sigmoid(a(b) * dt + c(b));  h' = tanh(f1(b)) (1 - g) + g tanh(f2(b))

    They run in one loop with batched products: a Python loop over steps is the slow part of a CfC on a GPU, and
    this makes a bidirectional layer cost about as much as one direction.

    With tau="fixed", dt = 1 and the outputs equal ncps for equal weights (tests/test_model.py).
    Otherwise dt = 1 / tau, tau in frames, one value per sequence and step:
        static   log tau = the `log_tau` passed in (a learned constant per band)
        liquid   log tau = `log_tau` + tau_range * tanh(w . h + b), w = b = 0 at init
    """

    def __init__(self, nin, nh, units, dirs=1, tau="fixed", tau_range=1.0):
        super().__init__()
        self.nin, self.nh, self.tau, self.tau_range = nin, nh, tau, tau_range
        self.w_in = nn.Parameter(torch.empty(dirs, nin + nh, units))
        self.b_in = nn.Parameter(torch.zeros(dirs, 1, units))
        self.w_out = nn.Parameter(torch.empty(dirs, units, 4 * nh))        # f1, f2, a, c in one product
        self.b_out = nn.Parameter(torch.zeros(dirs, 1, 4 * nh))
        for d in range(dirs):
            nn.init.xavier_uniform_(self.w_in.data[d])
            for w in self.w_out.data[d].chunk(4, 1):
                nn.init.xavier_uniform_(w)
        if tau == "liquid":
            self.w_tau = nn.Parameter(torch.zeros(dirs, nh, 1))
            self.b_tau = nn.Parameter(torch.zeros(dirs, 1, 1))

    def forward(self, x, log_tau=None):
        """x (dirs, B, T, nin), log_tau (B, 1) -> outputs (dirs, B, T, nh), log tau used (dirs, B, T) or None."""
        D, B, T, _ = x.shape
        # constant factors of the activation folded into the weights, input part computed for all steps at once
        w_x, w_h = (0.666 * self.w_in).split([self.nin, self.nh], 1)
        w_out = 1.7159 * self.w_out
        p = torch.baddbmm(0.666 * self.b_in, x.flatten(1, 2), w_x).view(D, B, T, -1)
        w_h, w_out, b_out = w_h.to(p.dtype), w_out.to(p.dtype), self.b_out.to(p.dtype)     # once, not every step
        h = p.new_zeros(D, B, self.nh)
        hs, taus = [], []
        for q in p.unbind(2):
            y = torch.baddbmm(b_out, torch.tanh(torch.baddbmm(q, h, w_h)), w_out)
            f, a, c = y.split([2 * self.nh, self.nh, self.nh], -1)
            if self.tau != "fixed":
                lt = log_tau.expand(D, -1, -1) if self.tau == "static" else \
                    log_tau + self.tau_range * torch.tanh(torch.baddbmm(self.b_tau, h, self.w_tau))
                a = a * torch.exp(-lt).to(a.dtype)
                taus.append(lt)
            h = torch.lerp(*torch.tanh(f).chunk(2, -1), torch.sigmoid(a + c))
            hs.append(h)
        return torch.stack(hs, 2), torch.cat(taus, 2) if taus else None


class BiRNN(nn.Module):
    """Bidirectional CfC / LSTM / GRU over (B, T, nin) -> (B, T, 2 nh). The cell switch is the BiCfC ablation."""

    def __init__(self, cell, nin, nh, units, tau="fixed", tau_range=1.0):
        super().__init__()
        self.cell = cell
        if cell == "cfc":
            self.rnn = CfC(nin, nh, units, 2, tau, tau_range)
        elif cell in ("lstm", "gru"):
            if tau != "fixed":
                raise ValueError(f"cell {cell!r} has no time constant: set model.bottleneck.tau.mode to fixed")
            self.rnn = (nn.LSTM if cell == "lstm" else nn.GRU)(nin, nh, batch_first=True, bidirectional=True)
        else:
            raise ValueError(f"model.bottleneck.cell must be cfc, lstm or gru, got {cell!r}")

    def forward(self, x, log_tau=None):
        if self.cell != "cfc":
            return self.rnn(x)[0], None
        (a, b), tau = self.rnn(torch.stack([x, x.flip(1)]), log_tau)
        if tau is not None:
            tau = (tau[0] + tau[1].flip(1)) / 2
        return torch.cat([a, b.flip(1)], -1), tau


# --- bands -----------------------------------------------------------------------------------------------------
class ErbScale:
    @staticmethod
    def rate(f):
        return 21.4 * math.log10(1 + 0.00437 * f)

    @staticmethod
    def rate_inv(e):
        return (10 ** (e / 21.4) - 1) / 0.00437

    @staticmethod
    def bandwidth(f):
        return 24.7 + f / 9.265


def band_edges(scale, n_bands, n_bins, fmax):
    """Edges (n_bands + 1 bin indices) of the split of n_bins bottleneck bins covering 0..fmax Hz.
    Every band has at least one bin, so ERB bands narrower than a bin become one bin wide."""
    if scale == "none":
        return list(range(n_bins + 1))
    if not 1 <= n_bands <= n_bins:
        raise ValueError(f"{n_bands} bands do not fit in {n_bins} bottleneck bins")
    if scale == "uniform":
        target = [n_bins * k / n_bands for k in range(n_bands + 1)]
    elif scale == "erb":
        top = ErbScale.rate(fmax)
        target = [ErbScale.rate_inv(top * k / n_bands) / fmax * n_bins for k in range(n_bands + 1)]
    else:
        raise ValueError(f"model.bottleneck.bands.scale must be erb, uniform or none, got {scale!r}")
    edges = [0]
    for k in range(1, n_bands + 1):
        edges.append(min(max(round(target[k]), edges[-1] + 1), n_bins - (n_bands - k)))
    return edges


class BandSplit(nn.Module):
    """(B, R, F, T) -> (B, K, T, N): each band has its own LayerNorm + Linear, as in Band-Split RNN.
    scale=none (the "no Multi-band" ablation): every bin is one sequence and all bins share the projection."""

    def __init__(self, r, dim, edges, shared):
        super().__init__()
        self.edges, self.shared = edges, shared
        widths = [1] if shared else [b - a for a, b in zip(edges, edges[1:])]
        self.inp = nn.ModuleList(nn.Sequential(nn.LayerNorm(r * w), nn.Linear(r * w, dim)) for w in widths)
        self.out = nn.ModuleList(nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, r * w)) for w in widths)

    def split(self, x):
        if self.shared:
            return self.inp[0](x.permute(0, 2, 3, 1))
        x = x.transpose(1, 3)                                  # (B, T, F, R)
        return torch.stack([m(x[:, :, a:b].flatten(2)) for m, a, b in zip(self.inp, self.edges, self.edges[1:])], 1)

    def merge(self, z):
        if self.shared:
            return self.out[0](z).permute(0, 3, 1, 2)
        B, _, T, _ = z.shape
        parts = [m(z[:, k]).view(B, T, b - a, -1)
                 for k, (m, a, b) in enumerate(zip(self.out, self.edges, self.edges[1:]))]
        return torch.cat(parts, 2).transpose(1, 3)


# --- dual axis -------------------------------------------------------------------------------------------------
class Fusion(nn.Module):
    """Merge the time branch and the frequency branch."""

    def __init__(self, kind, dim):
        super().__init__()
        self.kind = kind
        if kind in ("gated", "concat"):
            self.proj = nn.Linear(2 * dim, dim)
        elif kind != "sum":
            raise ValueError(f"model.bottleneck.fusion must be gated, concat or sum, got {kind!r}")

    def forward(self, t, f):
        if self.kind == "sum":
            return t + f
        p = self.proj(torch.cat([t, f], -1))
        if self.kind == "concat":
            return p
        g = torch.sigmoid(p)
        return g * t + (1 - g) * f


class AxisRNN(nn.Module):
    """LayerNorm -> BiRNN along one axis -> Linear, on (B, K, T, N)."""

    def __init__(self, axis, cell, dim, nh, units, tau, tau_range):
        super().__init__()
        self.axis = axis
        self.norm = nn.LayerNorm(dim)
        self.rnn = BiRNN(cell, dim, nh, units, tau, tau_range)
        self.proj = nn.Linear(2 * nh, dim)

    def forward(self, z, log_tau=None):
        B, K, T, N = z.shape
        x = self.norm(z)
        if self.axis == "time":                                # one sequence of T frames per band
            lt = None if log_tau is None else log_tau.repeat(B)[:, None].to(x.dtype)
            y, tau = self.rnn(x.reshape(B * K, T, N), lt)
            return self.proj(y).view(B, K, T, N), None if tau is None else tau.view(B, K, T)
        y, _ = self.rnn(x.transpose(1, 2).reshape(B * T, K, N))  # one sequence of K bands per frame
        return self.proj(y).view(B, T, K, N).transpose(1, 2), None


class DualAxisLayer(nn.Module):
    """parallel:   z + fusion(time(z), freq(z))          the two branches of the proposal
    sequential: z = z + time(z); z = z + freq(z)      interleaved as in Band-Split RNN
    With a single axis (ablations) the layer is z + branch(z)."""

    def __init__(self, axes, mode, fusion, cell, dim, nh, units, tau, log_tau0):
        super().__init__()
        if not axes or set(axes) - {"time", "freq"}:
            raise ValueError(f"model.bottleneck.axes must be a non-empty subset of [time, freq], got {axes}")
        if mode not in ("parallel", "sequential"):
            raise ValueError(f"model.bottleneck.mode must be parallel or sequential, got {mode!r}")
        self.mode, self.tau_mode, self.tau_trace = mode, tau["mode"], None
        rng = float(tau["range"])
        self.time = AxisRNN("time", cell, dim, nh, units, tau["mode"], rng) if "time" in axes else None
        # bands have no elapsed time between them, so the frequency axis always keeps dt = 1
        self.freq = AxisRNN("freq", cell, dim, nh, units, "fixed", rng) if "freq" in axes else None
        self.fuse = Fusion(fusion, dim) if len(axes) == 2 and mode == "parallel" else None
        if tau["mode"] not in ("fixed", "static", "liquid"):
            raise ValueError(f"model.bottleneck.tau.mode must be fixed, static or liquid, got {tau['mode']!r}")
        if tau["mode"] == "static" and self.time is not None:
            self.log_tau = nn.Parameter(log_tau0.clone())
        elif tau["mode"] == "liquid":
            self.register_buffer("log_tau", log_tau0.clone())

    def forward(self, z):
        lt = getattr(self, "log_tau", None)
        if self.time is None:
            return z + self.freq(z)[0]
        t, trace = self.time(z, lt)
        self.tau_trace = None if trace is None else trace.detach()
        if self.freq is None:
            return z + t
        if self.mode == "sequential":
            z = z + t
            return z + self.freq(z)[0]
        return z + self.fuse(t, self.freq(z)[0])


class MultiBandDualAxis(nn.Module):
    """The proposed bottleneck, residual around the CNN features:
    1x1 conv C -> R, band split, `layers` dual-axis layers, band merge, 1x1 conv R -> C."""

    def __init__(self, channels, n_bins, fmax, c):
        super().__init__()
        b, dim, r = c["bands"], int(c["dim"]), int(c["bands"]["reduce"])
        self.edges = band_edges(b["scale"], int(b["n"]), n_bins, fmax)
        hz = fmax / n_bins
        self.centres = [(lo + hi) / 2 * hz for lo, hi in zip(self.edges, self.edges[1:])]
        # tau0: narrow low bands ring longer (tau ~ 1 / bandwidth), compressed by `slope`, geometric mean 1 frame
        log_bw = torch.tensor([math.log(ErbScale.bandwidth(f)) for f in self.centres])
        log_tau0 = -float(c["tau"]["slope"]) * (log_bw - log_bw.mean())
        self.reduce = nn.Conv2d(channels, r, 1)
        self.bands = BandSplit(r, dim, self.edges, shared=b["scale"] == "none")
        self.layers = nn.ModuleList(
            DualAxisLayer(list(c["axes"]), c["mode"], c["fusion"], c["cell"], dim, int(c["hidden"]),
                          int(c["backbone"]), c["tau"], log_tau0) for _ in range(int(c["layers"])))
        self.expand = nn.Conv2d(r, channels, 1)

    def forward(self, x):
        z = self.bands.split(self.reduce(x))
        for layer in self.layers:
            z = layer(z)
        return x + self.expand(self.bands.merge(z))


class PlainRNN(nn.Module):
    """Bottleneck of the earlier Liquid U-Net: a BiRNN over time, every frequency bin an independent sequence,
    hidden = C / 2 per direction, no residual. cell=cfc -> Liquid U-Net, cell=lstm -> LSTM U-Net baseline."""

    def __init__(self, channels, c):
        super().__init__()
        self.rnn = BiRNN(c["cell"], channels, channels // 2, int(c["backbone"]))

    def forward(self, x):
        B, C, F_, T = x.shape
        y, _ = self.rnn(x.permute(0, 2, 3, 1).reshape(B * F_, T, C))
        return y.view(B, F_, T, C).permute(0, 3, 1, 2)


def build_bottleneck(channels, n_bins, fmax, c):
    kind = c["type"]
    if kind == "mbda":
        return MultiBandDualAxis(channels, n_bins, fmax, c)
    if kind == "plain":
        return PlainRNN(channels, c)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"model.bottleneck.type must be mbda, plain or none, got {kind!r}")
