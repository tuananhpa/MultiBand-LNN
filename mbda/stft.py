"""Waveform <-> spectrogram, network input features, and separation of whole tracks with the mixture phase."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Frontend(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        a = cfg["audio"]
        self.n_fft, self.hop, self.n_freq = int(a["n_fft"]), int(a["hop"]), int(a["n_freq"])
        self.ifeat = bool(cfg["model"]["ifeat"])
        self.register_buffer("win", torch.hann_window(self.n_fft), persistent=False)
        k = torch.arange(self.n_fft // 2 + 1)
        adv = -2 * math.pi * ((k * self.hop) % self.n_fft) / self.n_fft
        self.register_buffer("rot", torch.polar(torch.ones(len(k)), adv)[:, None], persistent=False)

    def stft(self, x):
        """(..., L) -> complex (..., F, T), T = 1 + L // hop."""
        X = torch.stft(x.reshape(-1, x.shape[-1]), self.n_fft, self.hop, window=self.win, return_complex=True)
        return X.view(*x.shape[:-1], *X.shape[-2:])

    def istft(self, X, length):
        x = torch.istft(X.reshape(-1, *X.shape[-2:]), self.n_fft, self.hop, window=self.win, length=length)
        return x.view(*X.shape[:-2], length)

    def features(self, X):
        """Mixture STFT (B, C, F, T) -> network input (B, C or 2C, n_freq, T): log(1 + |X|), and with `ifeat`
        the sine of the phase advance beyond the bin centre's (LRF's instantaneous-frequency feature,
        s = z[t] conj(z[t-1]) e^{-i w}, normalised without angle() so silence gives 0)."""
        f = torch.log1p(X.abs())
        if self.ifeat:
            s = X[..., 1:] * X[..., :-1].conj() * self.rot
            f = torch.cat([f, F.pad(s.imag / (s.abs() + 1e-8), (1, 0))], 1)
        return f[..., :self.n_freq, :]


def full_band(masks, n_bins):
    """Masks cover n_freq bins; the bins above (Nyquist) copy the top one."""
    return torch.cat([masks, masks[..., -1:, :].expand(*masks.shape[:-2], n_bins - masks.shape[-2], -1)], -2)


@torch.no_grad()
def separate(net, front, mix, frames, overlap, batch, amp):
    """mix (C, L) on the model's device -> estimates (S, C, L): masks of overlapping patches of `frames` frames,
    cross-faded with a triangular window, times the mixture STFT (mixture phase)."""
    X = front.stft(mix[None])
    feats = front.features(X)[0]
    T = feats.shape[-1]
    hop = max(1, round(frames * (1 - overlap)))
    n = 1 + max(0, math.ceil((T - frames) / hop))
    feats = F.pad(feats, (0, (n - 1) * hop + frames - T))
    # never zero, so the first and last frames (covered by one patch) are still normalised correctly
    w = 1 - (torch.arange(frames, device=mix.device) + 0.5 - frames / 2).abs() / (frames / 2) if overlap else \
        torch.ones(frames, device=mix.device)
    acc, norm = None, torch.zeros(feats.shape[-1], device=mix.device)
    for i in range(0, n, batch):
        idx = range(i, min(i + batch, n))
        with torch.autocast(mix.device.type, dtype=torch.float16, enabled=amp):
            m = net(torch.stack([feats[..., k * hop:k * hop + frames] for k in idx]))
        m = m.float() * w
        if acc is None:
            acc = torch.zeros(*m.shape[1:-1], feats.shape[-1], device=mix.device)
        for j, k in enumerate(idx):
            acc[..., k * hop:k * hop + frames] += m[j]
            norm[k * hop:k * hop + frames] += w
    masks = (acc / norm)[..., :T]
    if not torch.isfinite(masks).all():                        # never let NaN turn into an empty cell of a table
        raise FloatingPointError("the network returned non-finite masks (try --set train.amp=false)")
    return front.istft(full_band(masks, X.shape[-2]) * X, mix.shape[-1])
