"""U-Net with a shared encoder, a liquid bottleneck and one of three decoder strategies.

    masks = net(feats)      feats (B, C_in, F, T) -> masks (B, S, C, F, T) in [0, 1]

decoder.type  independent   S decoders, one per source (proposal, content 4)
              conditioned   one decoder run once per source, told which one by FiLM or concatenation (content 5)
              shared        one decoder with S output masks and no condition: the "no conditioning" ablation. A
                            conditioned decoder without its condition would give S identical outputs, so the
                            outputs have to be told apart by their channel (multi-channel U-Net, Kadandale 2020).
"""
import torch
import torch.nn as nn

from mbda.liquid import build_bottleneck

LEVELS = 4


def conv_block(nin, nout, norm):
    layers = []
    for a, b in ((nin, nout), (nout, nout)):
        layers.append(nn.Conv2d(a, b, 3, padding=1, bias=norm == "none"))
        if norm == "batch":
            layers.append(nn.BatchNorm2d(b))
        elif norm != "none":
            raise ValueError(f"model.norm must be batch or none, got {norm!r}")
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class FiLM(nn.Module):
    """x -> (1 + gamma(cond)) x + beta(cond), identity at init."""

    def __init__(self, cond_dim, channels):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        g, b = self.proj(cond)[..., None, None].chunk(2, 1)
        return x * (1 + g) + b


class Decoder(nn.Module):
    def __init__(self, c, n_out, norm, cond_dim=0, inject=None):
        super().__init__()
        self.inject = inject
        extra = cond_dim if inject == "concat" else 0
        chans = [c * 2 ** i for i in range(LEVELS, 0, -1)]     # 16c, 8c, 4c, 2c
        self.up = nn.ModuleList(nn.ConvTranspose2d(n, n // 2, 2, stride=2) for n in chans)
        self.dec = nn.ModuleList(conv_block(n + extra, n // 2, norm) for n in chans)
        self.film = nn.ModuleList(FiLM(cond_dim, n // 2) for n in chans) if inject == "film" else None
        self.out = nn.Conv2d(c, n_out, 1)

    def forward(self, x, skips, cond=None):
        for i, (up, dec) in enumerate(zip(self.up, self.dec)):
            x = torch.cat([up(x), skips[-1 - i]], 1)
            if self.inject == "concat":
                x = torch.cat([x, cond[..., None, None].expand(-1, -1, *x.shape[2:])], 1)
            x = dec(x)
            if self.film is not None:
                x = self.film[i](x, cond)
        return self.out(x)


class SourceCondition(nn.Module):
    """Condition vector of every source: one-hot or a learned embedding, then a small MLP."""

    def __init__(self, n_sources, kind, dim):
        super().__init__()
        if kind == "embedding":
            table = nn.Parameter(torch.randn(n_sources, dim))
        elif kind == "onehot":
            table = nn.Parameter(torch.eye(n_sources), requires_grad=False)
        else:
            raise ValueError(f"model.decoder.cond must be embedding or onehot, got {kind!r}")
        self.table = table
        self.mlp = nn.Sequential(nn.Linear(table.shape[1], dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))

    def forward(self):
        return self.mlp(self.table)


class MBDALiquidUNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, a = cfg["model"], cfg["audio"]
        c, norm, d = int(m["base_ch"]), m["norm"], m["decoder"]
        self.S, self.C = len(cfg["data"]["sources"]), int(a["channels"])
        self.mask, self.kind = m["mask"], d["type"]
        if self.mask not in ("sigmoid", "softmax"):
            raise ValueError(f"model.mask must be sigmoid or softmax, got {self.mask!r}")
        n_freq, stride = int(a["n_freq"]), 2 ** LEVELS
        if n_freq % stride:
            raise ValueError(f"audio.n_freq must be a multiple of {stride}")

        n_in = self.C * (2 if m["ifeat"] else 1)
        widths = [n_in] + [c * 2 ** i for i in range(LEVELS)]
        self.enc = nn.ModuleList(conv_block(x, y, norm) for x, y in zip(widths, widths[1:]))
        self.pool = nn.AvgPool2d(2)
        self.mid = conv_block(widths[-1], 2 * widths[-1], norm)
        fmax = n_freq * a["sample_rate"] / a["n_fft"]
        self.bottleneck = build_bottleneck(2 * widths[-1], n_freq // stride, fmax, m["bottleneck"])

        if self.kind == "independent":
            self.decoders = nn.ModuleList(Decoder(c, self.C, norm) for _ in range(self.S))
        elif self.kind == "shared":
            self.decoder = Decoder(c, self.S * self.C, norm)
        elif self.kind == "conditioned":
            if d["inject"] not in ("film", "concat"):
                raise ValueError(f"model.decoder.inject must be film or concat, got {d['inject']!r}")
            self.cond = SourceCondition(self.S, d["cond"], int(d["cond_dim"]))
            self.decoder = Decoder(c, self.C, norm, int(d["cond_dim"]), d["inject"])
        else:
            raise ValueError(f"model.decoder.type must be independent, conditioned or shared, got {self.kind!r}")

    def forward(self, x):
        B = x.shape[0]
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(self.mid(x))

        if self.kind == "independent":
            y = torch.stack([d(x, skips) for d in self.decoders], 1)
        elif self.kind == "shared":
            y = self.decoder(x, skips).unflatten(1, (self.S, self.C))
        else:
            rep = lambda t: t.repeat_interleave(self.S, 0)  # noqa: E731 -- B items x S conditions as one batch
            y = self.decoder(rep(x), [rep(s) for s in skips], self.cond().repeat(B, 1)).unflatten(0, (B, self.S))
        return y.softmax(1) if self.mask == "softmax" else y.sigmoid()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
