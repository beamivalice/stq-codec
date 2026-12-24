"""2-D PAIR1 tail-biting Viterbi encoder and tile bitstream packer."""

from __future__ import annotations

import numpy as np

from .decode import (
    TILE,
    TILE_VALUES,
    TENSOR_CORE_PERM,
    Rate,
    Window,
    decode_pair1_vec,
)
from .tables import pair1_row

PAIRS: int = TILE_VALUES // 2  # 128
FULL_PIN_PASS: int = PAIRS // 2  # 64
H_INF: float = 65504.0
_TENSOR_CORE_PERM_ARR = np.asarray(TENSOR_CORE_PERM, dtype=np.intp)


def ksteps(rate: Rate | int) -> tuple[int, ...]:
    """Fresh bits per pair step j in 0..7 (periodic mod 8): floor((j+1)n/8) - floor(jn/8)."""
    r = rate if isinstance(rate, Rate) else Rate(rate)
    return tuple((((j + 1) * r.n) >> 3) - ((j * r.n) >> 3) for j in range(8))


def _build_pair_lut(rate: Rate, window: Window) -> tuple[np.ndarray, np.ndarray]:
    width = window.bits()
    row = pair1_row(rate.n)
    cws = np.arange(1 << width, dtype=np.uint32)
    w0_bits, w1_bits = decode_pair1_vec(cws, row)
    return (
        w0_bits.view(np.float16).astype(np.float32),
        w1_bits.view(np.float16).astype(np.float32),
    )


def pair_viterbi_tile(
    x_tc: np.ndarray,
    rate: Rate | int,
    *,
    window: Window | int | str = Window.W16,
    pin_pass: int = FULL_PIN_PASS,
) -> np.ndarray:
    """Run exact 2-pass tail-biting 2-D PAIR1 Viterbi search on a 256-weight tensor-core tile.

    Args:
        x_tc: Target tile in tensor-core order, shape ``(256,)``, dtype float32.
        rate: STQ tile rate (even ``n`` in ``[24, 64]``).
        window: ``16``, ``18``, or ``"16+18"``.
        pin_pass: Pass-0 half-width in pair steps (default 64 = full tile).

    Returns:
        Array of 128 full-width pair codewords (``uint32[128]``).
    """
    r = rate if isinstance(rate, Rate) else Rate(rate)
    win = Window.parse(window).effective_for_rate(r)
    width = win.bits()
    if width not in (16, 18) or (width == 18 and r.n < 44):
        raise ValueError(f"PAIR1 search supports W16 (n=24..64) and W18 (n=44..64), got W{width}, n={r.n}")

    x = np.asarray(x_tc, dtype=np.float32).reshape(TILE_VALUES)
    w0, w1 = _build_pair_lut(r, win)
    ks = ksteps(r)
    kmin = min(ks)
    stride = 1 << (width - kmin)
    back = np.empty((PAIRS, stride), dtype=np.uint8)
    out = np.empty(PAIRS, dtype=np.uint32)

    pin = 0
    pinned = False
    for p_idx in range(2):
        steps = 2 * pin_pass if p_idx == 0 else PAIRS
        roll = PAIRS - pin_pass if p_idx == 0 else 0
        prev = np.full(stride, H_INF, dtype=np.float16)
        curr = np.full(stride, H_INF, dtype=np.float16)

        for step in range(steps):
            pi = (step + roll) & (PAIRS - 1)
            kc = ks[pi & 7]
            kn = ks[(pi + 1) & 7]
            sb = width - kn
            edges = 1 << sb
            kk = 1 << kn
            t0 = np.float32(x[2 * pi])
            t1 = np.float32(x[2 * pi + 1])

            best = np.full(edges, H_INF, dtype=np.float32)
            bf = np.zeros(edges, dtype=np.uint8)
            prev_f32 = prev.astype(np.float32) if step > 0 else None
            edge_idx = np.arange(edges, dtype=np.uint32)

            for a in range(kk):
                base = a << sb
                d0 = w0[base : base + edges] - t0
                d1 = w1[base : base + edges] - t1
                if step == 0:
                    err = np.minimum(d0 * d0 + d1 * d1, np.float32(H_INF))
                    if pinned:
                        ok = ((base | edge_idx) >> np.uint32(kc)) == np.uint32(pin)
                        err = np.where(ok, err, np.float32(H_INF))
                else:
                    assert prev_f32 is not None
                    pv = prev_f32[(base | edge_idx) >> np.uint32(kc)]
                    err = pv + d0 * d0 + d1 * d1
                lt = err < best
                best = np.where(lt, err, best)
                bf = np.where(lt, np.uint8(a), bf)

            curr[:edges] = best.astype(np.float16)
            back[pi, :edges] = bf
            prev, curr = curr, prev

        if p_idx == 0:
            closing = 1 << (width - ks[(roll + steps) & 7])
            prev_c = prev[:closing].astype(np.float32)
            min_val = float(prev_c.min())
            edge = int(np.argmin(prev_c)) if min_val < H_INF else 0
        else:
            edge = pin

        for st in range(steps - 1, -1, -1):
            pi = (st + roll) & (PAIRS - 1)
            sb = width - ks[(pi + 1) & 7]
            cw = (int(back[pi, edge]) << sb) | edge
            edge = cw >> ks[pi & 7]
            if p_idx == 1:
                out[pi] = cw
            elif pi == 0:
                break
        pin = edge
        pinned = True

    return out


def expand_scalar(rate: Rate | int, pair_cws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand 128 PAIR1 pair codewords into 256 per-weight 16-bit states and fresh-bit counts."""
    r = rate if isinstance(rate, Rate) else Rate(rate)
    cws = np.asarray(pair_cws, dtype=np.uint32) & np.uint32(0xFFFF)
    if cws.shape != (PAIRS,):
        raise ValueError(f"expected 128 pair codewords, got {cws.shape}")
    ks = np.array([r.fresh_bits(t) for t in range(TILE_VALUES)], dtype=np.uint8)
    states = np.empty(TILE_VALUES, dtype=np.uint16)
    for j in range(PAIRS):
        ke = int(ks[2 * j])
        ko = int(ks[2 * j + 1])
        c = int(cws[j])
        prev = int(cws[(j + PAIRS - 1) % PAIRS])
        states[2 * j + 1] = c & 0xFFFF
        states[2 * j] = (((prev << ke) | ((c >> ko) & ((1 << ke) - 1))) & 0xFFFF)
    return states, ks


def pack_states(rate: Rate | int, ks: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Pack 256 trellis states and fresh-bit counts into a uint16[n] tile bitstream."""
    r = rate if isinstance(rate, Rate) else Rate(rate)
    out = np.zeros(r.halfwords, dtype=np.uint16)
    for t in range(TILE_VALUES):
        k = int(ks[t])
        cw = int(states[t])
        end = r.bit_end(t)
        for b in range(k):
            bit = (cw >> (k - 1 - b)) & 1
            p = end - k + b
            half_index = (p // 32) * 2 + (1 if (p % 32) < 16 else 0)
            out[half_index] |= np.uint16(bit << (15 - (p % 16)))
    return out


def encode_tile(
    tile_row_major: np.ndarray,
    rate: Rate | int,
    *,
    window: Window | int | str = Window.W16,
    pin_pass: int = FULL_PIN_PASS,
) -> np.ndarray:
    """Encode a row-major ``(16, 16)`` FP32 tile into a packed PAIR1 ``uint16[n]`` bitstream."""
    mat = np.asarray(tile_row_major, dtype=np.float32).reshape(TILE_VALUES)
    x_tc = mat[_TENSOR_CORE_PERM_ARR]
    pair_cws = pair_viterbi_tile(x_tc, rate, window=window, pin_pass=pin_pass)
    states, ks = expand_scalar(rate, pair_cws)
    return pack_states(rate, ks, states)
