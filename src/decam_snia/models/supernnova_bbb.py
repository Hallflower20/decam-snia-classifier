"""Bayes-by-Backprop SuperNNova (Blundell et al. 2015; Fortunato et al. 2017).

Every weight has a variational Gaussian posterior ``q(w) = N(μ, σ²)``, ``σ = softplus(ρ) + 1e-5``.
One weight realization is drawn **per forward pass** and reused across all time steps. The prior
is the Blundell scale mixture ``π N(0, σ1²) + (1-π) N(0, σ2²)`` with SuperNNova defaults
``π = 0.75, log σ1 = -1, log σ2 = -7``. The KL term ``log q(w) - log P(w)`` (single-sample MC
estimate at the sampled weights, as in Blundell+15) is exposed via :meth:`SuperNNovaBBBRNN.kl`;
the trainer scales it by ``1 / (M · B)`` in the ELBO.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from decam_snia.models.supernnova_rnn import length_mask, masked_mean, predictive_summary

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


class ScaleMixturePrior:
    def __init__(self, pi: float = 0.75, log_sigma1: float = -1.0, log_sigma2: float = -7.0):
        self.pi, self.ls1, self.ls2 = pi, log_sigma1, log_sigma2

    def log_prob(self, w: torch.Tensor) -> torch.Tensor:
        def lognorm(ls):
            return -LOG_SQRT_2PI - ls - 0.5 * w.pow(2) * math.exp(-2 * ls)

        a = math.log(self.pi) + lognorm(self.ls1)
        b = math.log(1 - self.pi) + lognorm(self.ls2)
        return torch.logaddexp(a, b).sum()


def gaussian_log_prob(w: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return (-LOG_SQRT_2PI - sigma.log() - 0.5 * ((w - mu) / sigma).pow(2)).sum()


class BayesParam(nn.Module):
    """A variational tensor parameter ``(μ, ρ)``; :meth:`sample` returns ``(w, log q - log p)``."""

    def __init__(self, shape, prior: ScaleMixturePrior, mu_range: float = 0.1, rho_init: float = -3.0):
        super().__init__()
        self.mu = nn.Parameter(torch.empty(shape).uniform_(-mu_range, mu_range))
        self.rho = nn.Parameter(torch.full(shape, float(rho_init)))
        self.prior = prior

    @property
    def sigma(self) -> torch.Tensor:
        return F.softplus(self.rho) + 1e-5

    def sample(self, stochastic: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        sigma = self.sigma
        if stochastic:
            w = self.mu + torch.randn_like(self.mu) * sigma
        else:
            w = self.mu
        kl = gaussian_log_prob(w, self.mu, sigma) - self.prior.log_prob(w)
        return w, kl


class BayesLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, prior: ScaleMixturePrior, rho_init: float = -3.0):
        super().__init__()
        r = 1.0 / math.sqrt(in_f)
        self.weight = BayesParam((out_f, in_f), prior, r, rho_init)
        self.bias = BayesParam((out_f,), prior, r, rho_init)
        self.kl = torch.tensor(0.0)
        self.stochastic = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, k1 = self.weight.sample(self.stochastic)
        b, k2 = self.bias.sample(self.stochastic)
        self.kl = k1 + k2
        return F.linear(x, w, b)


class BayesGRULayer(nn.Module):
    """Single-direction GRU layer with Bayesian weights sampled once per forward (reused over time)."""

    def __init__(self, in_f: int, hidden: int, prior: ScaleMixturePrior, rho_init: float = -3.0):
        super().__init__()
        r = 1.0 / math.sqrt(hidden)
        self.hidden = hidden
        self.w_ih = BayesParam((3 * hidden, in_f), prior, r, rho_init)
        self.w_hh = BayesParam((3 * hidden, hidden), prior, r, rho_init)
        self.b_ih = BayesParam((3 * hidden,), prior, r, rho_init)
        self.b_hh = BayesParam((3 * hidden,), prior, r, rho_init)
        self.kl = torch.tensor(0.0)
        self.n_weight_samples = 0
        self.stochastic = True
        self.last_weights: tuple | None = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``x [B, L, in]``, ``mask [B, L]`` (True = valid; padded steps keep the previous state)."""
        (w_ih, k1), (w_hh, k2) = self.w_ih.sample(self.stochastic), self.w_hh.sample(self.stochastic)
        (b_ih, k3), (b_hh, k4) = self.b_ih.sample(self.stochastic), self.b_hh.sample(self.stochastic)
        self.kl = k1 + k2 + k3 + k4
        self.n_weight_samples += 1
        self.last_weights = (w_ih, w_hh)
        B, L, _ = x.shape
        gi_all = F.linear(x, w_ih, b_ih)  # [B, L, 3H] – same sampled weights for every step
        h = x.new_zeros(B, self.hidden)
        outs = []
        m = mask.unsqueeze(-1).to(x.dtype)
        for t in range(L):
            gi = gi_all[:, t]
            gh = F.linear(h, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, -1)
            h_r, h_z, h_n = gh.chunk(3, -1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h_new = (1 - z) * n + z * h
            h = m[:, t] * h_new + (1 - m[:, t]) * h
            outs.append(h)
        return torch.stack(outs, 1)


def reverse_padded(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reverse each sequence within its own length (padding stays at the end)."""
    B, L = x.shape[:2]
    ar = torch.arange(L, device=x.device)[None].expand(B, L)
    idx = torch.where(ar < lengths[:, None], lengths[:, None] - 1 - ar, ar)
    return x.gather(1, idx.unsqueeze(-1).expand_as(x))


class SuperNNovaBBBRNN(nn.Module):
    """2-layer bidirectional Bayesian GRU → masked mean pool → :class:`BayesLinear` head."""

    def __init__(self, input_dim: int = 13, hidden_dim: int = 32, num_layers: int = 2, num_classes: int = 2,
                 pi: float = 0.75, log_sigma1: float = -1.0, log_sigma2: float = -7.0, rho_init: float = -3.0):
        super().__init__()
        self.prior = ScaleMixturePrior(pi, log_sigma1, log_sigma2)
        self.fwd = nn.ModuleList()
        self.bwd = nn.ModuleList()
        d = input_dim
        for _ in range(num_layers):
            self.fwd.append(BayesGRULayer(d, hidden_dim, self.prior, rho_init))
            self.bwd.append(BayesGRULayer(d, hidden_dim, self.prior, rho_init))
            d = 2 * hidden_dim
        self.head = BayesLinear(2 * hidden_dim, num_classes, self.prior, rho_init)

    def set_stochastic(self, flag: bool) -> None:
        for m in self.modules():
            if hasattr(m, "stochastic"):
                m.stochastic = flag

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        mask = length_mask(lengths, L)
        h = x
        for f, b in zip(self.fwd, self.bwd):
            hf = f(h, mask)
            hb = reverse_padded(b(reverse_padded(h, lengths), mask), lengths)
            h = torch.cat([hf, hb], -1)
        return masked_mean(h, mask)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x, lengths))

    def kl(self) -> torch.Tensor:
        """Sum of ``log q(w|θ) - log P(w)`` over every Bayesian module (from the last forward)."""
        tot = 0.0
        for m in self.modules():
            if isinstance(m, (BayesGRULayer, BayesLinear)):
                tot = tot + m.kl
        return tot

    @torch.no_grad()
    def predict_mc(self, x: torch.Tensor, lengths: torch.Tensor, n_samples: int = 50) -> dict:
        self.eval()
        self.set_stochastic(True)
        probs = torch.stack([F.softmax(self(x, lengths).float(), -1) for _ in range(n_samples)])
        return predictive_summary(probs)


def elbo_loss(logits: torch.Tensor, y: torch.Tensor, kl: torch.Tensor, n_batches: int, batch_size: int,
              beta: float = 1.0, weight: torch.Tensor | None = None,
              sample_weight: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``CE + β · KL / (M · B)`` → ``(loss, ce, scaled_kl)``."""
    ce = F.cross_entropy(logits.float(), y, weight=weight, reduction="none")
    ce = (ce * sample_weight).sum() / sample_weight.sum() if sample_weight is not None else ce.mean()
    scaled = kl / float(n_batches * batch_size)
    return ce + beta * scaled, ce, scaled
