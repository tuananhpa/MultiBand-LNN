"""Training loss of the proposal, on magnitudes (the phase is the mixture's):

    L = sum_s w_s (mask * L1(M_s, IRM_s) + spec * L1(M_s |X|, |S_s|)) / S  +  mixcons * L1(sum_s M_s |X|, |X|)

w_s, the multi-task weights (loss.weighting):
    static   loss.source_weights
    dwa      dynamic weight average, as used by Kadandale et al. 2020: w_s = S softmax(r_s / T) with
             r_s = L_s(epoch-1) / L_s(epoch-2); a source whose loss falls more slowly gets a larger weight
"""
import torch
import torch.nn as nn


class SeparationLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c = cfg["loss"]
        self.mask, self.spec, self.mixcons = float(c["mask"]), float(c["spec"]), float(c["mixcons"])
        self.kind, self.temp = c["weighting"], float(c["dwa_temperature"])
        self.sources = list(cfg["data"]["sources"])
        S = len(self.sources)
        w = torch.tensor([float(x) for x in c["source_weights"]])
        if len(w) != S:
            raise ValueError("loss.source_weights needs one value per source")
        if self.kind not in ("static", "dwa"):
            raise ValueError(f"loss.weighting must be static or dwa, got {self.kind!r}")
        self.register_buffer("w", w)
        # buffers, so a resumed run keeps its weights
        self.register_buffer("prev", torch.zeros(2, S))        # mean loss per source of the last two epochs
        self.register_buffer("acc", torch.zeros(S))
        self.register_buffer("n", torch.zeros(()))

    def forward(self, masks, mix_mag, src_mag):
        """masks, src_mag (B, S, C, F, T), mix_mag (B, C, F, T) -> loss, {name: float tensor}."""
        X = mix_mag[:, None]
        irm = (src_mag / (X + 1e-8)).clamp(0, 1)
        dims = (0, 2, 3, 4)
        l_mask = (masks - irm).abs().mean(dims)
        l_spec = (masks * X - src_mag).abs().mean(dims)
        l_mix = ((masks.sum(1) - 1).abs() * mix_mag).mean()
        per = self.mask * l_mask + self.spec * l_spec
        loss = (self.w * per).mean() + self.mixcons * l_mix
        with torch.no_grad():
            if torch.isfinite(per).all():
                self.acc += per
                self.n += 1
        parts = {"loss": loss, "mask": l_mask.mean(), "spec": l_spec.mean(), "mixcons": l_mix,
                 **{f"loss_{s}": per[i] for i, s in enumerate(self.sources)}}
        return loss, {k: v.detach() for k, v in parts.items()}

    def end_epoch(self):
        """Update the DWA weights from the epoch that just ended."""
        mean = self.acc / self.n.clamp(min=1)
        self.prev[0], self.prev[1] = self.prev[1].clone(), mean
        self.acc.zero_()
        self.n.zero_()
        if self.kind == "dwa" and (self.prev[0] > 0).all():
            self.w = len(self.w) * torch.softmax(self.prev[1] / self.prev[0] / self.temp, 0)
        return {f"w_{s}": float(self.w[i]) for i, s in enumerate(self.sources)}
