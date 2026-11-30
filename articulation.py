"""Articulation transforms (strike position, stick height, snare wires ...) learned from matched
recordings of one drum, applied to any hit's latent sequence.

A pair (a, b) is the same drum played two ways with everything else equal (e.g. MDLib2.2 centre vs edge
strikes at the same intensity and stick height). b is first re-timed onto a's timeline (peak and tail
length, as in the aligned morphs), so what is left is how the frames differ at the same moment of the
hit. Those differences live on a canonical timeline: HEAD frames before the peak, then the tail in
units of the hit's own tail length L (peak -> last frame within -30 dB). On another hit they are read
back at that hit's own peak and tail length, so an articulation learned on a short snare stretches over
a long tom. Kinds (all scaled by an amount s; s = 1 is the learned change, s < 0 goes the other way):

  const           mean offset over sounding frames, added on the sounding frames (like the plugin controls)
  stretch         tail length x ratio^s only (ratio = geometric-mean tail-length ratio b / a)
  const+stretch   both
  delta           time-varying offset delta(u) on the canonical timeline
  delta+stretch   delta, then the tail stretch (b = stretch(a + delta), the order it was learned in)
  affine+stretch  z + s ((alpha(u) - 1) z + beta(u)), per channel and canonical frame (ridge-shrunk
                  towards alpha = 1), then the stretch
"""
import math
import torch
from drum_engine import warp, align_src, stretch_tail

HEAD, U_MAX, U_STEP = 8, 6.0, 1 / 16
GRID = torch.cat([torch.arange(-HEAD, 1).float(), torch.arange(1, int(U_MAX / U_STEP) + 1).float() * U_STEP])
KINDS = ['const', 'stretch', 'const+stretch', 'delta', 'delta+stretch', 'affine+stretch']


def to_canon(x, peak, L):
    """x (D, T) on a hit with peak frame `peak` and tail length L -> (D, G); NaN past the window."""
    T = x.shape[-1]
    pos = torch.where(GRID <= 0, peak + GRID, peak + GRID * L)
    valid = (pos >= 0) & (pos <= T - 1)
    pc = pos.clamp(0, T - 1)
    lo = pc.floor().long(); hi = (lo + 1).clamp(max=T - 1); w = pc - lo
    out = x[:, lo] * (1 - w) + x[:, hi] * w
    out[:, ~valid] = float('nan')
    return out


def from_canon(c, peak, L, T):
    """(D, G) -> (D, T) on a hit with this peak and tail length; 0 outside the grid."""
    t = torch.arange(T).float()
    idx = torch.where(t <= peak, t - peak + HEAD, HEAD + (t - peak) / (L * U_STEP))
    inside = (idx >= 0) & (idx <= len(GRID) - 1)
    ic = idx.clamp(0, len(GRID) - 1)
    lo = ic.floor().long(); hi = (lo + 1).clamp(max=len(GRID) - 1); w = ic - lo
    out = c[:, lo] * (1 - w) + c[:, hi] * w
    out[:, ~inside] = 0
    return out


def _nanmean(x, dim=0):
    n = (~x.isnan()).sum(dim)
    return torch.where(n > 0, x.nan_to_num().sum(dim) / n.clamp(min=1), torch.zeros(()))


def learn(pairs, pad, lam=1.0):
    """pairs: list of dicts a, b with 'mu' (D, T), 'act' (T,) bool, 'peak', 'L' (frames).
    pad: silence latent (D,) for re-timing past the window."""
    A, B, C, R = [], [], [], []
    for a, b in pairs:
        T = a['mu'].shape[-1]
        f = lambda v: torch.tensor([float(v)])
        src = align_src(f(b['peak']), f(b['peak'] + b['L']), f(a['peak']), f(a['L']), T)
        zb = warp(b['mu'][None], src, pad)[0]
        A.append(to_canon(a['mu'], a['peak'], a['L'])); B.append(to_canon(zb, a['peak'], a['L']))
        C.append(b['mu'][:, b['act']].mean(1) - a['mu'][:, a['act']].mean(1))
        R.append(math.log(b['L'] / a['L']))
    A, B = torch.stack(A), torch.stack(B)
    am, bm = _nanmean(A), _nanmean(B)
    cov, var = _nanmean((A - am) * (B - bm)), _nanmean((A - am) ** 2)
    v0 = lam * float(var.mean())
    alpha = (cov + v0) / (var + v0)
    return dict(const=torch.stack(C).mean(0), delta=_nanmean(B - A), alpha=alpha, beta=bm - alpha * am,
                ratio=math.exp(sum(R) / len(R)), n=len(pairs))


def apply(z, art, s, peak, L, kind, act=None, pad=None, head=2):
    """z (D, T) -> z with the articulation at amount s. peak, L: the hit's timing (frames);
    act: its sounding frames (for 'const'); pad: silence latent for the stretch."""
    if s == 0:
        return z
    D, T = z.shape
    if kind.startswith('const'):
        z = z + s * art['const'][:, None] * act[None].float()
    elif kind.startswith('delta'):
        z = z + s * from_canon(art['delta'], peak, L, T)
    elif kind.startswith('affine'):
        z = z + s * (from_canon(art['alpha'] - 1, peak, L, T) * z + from_canon(art['beta'], peak, L, T))
    if kind.endswith('stretch'):
        r = art['ratio'] ** s
        if abs(r - 1) > 1e-3:
            z = stretch_tail(z[None], torch.tensor([float(peak) + head]), r, pad)[0]
    return z
