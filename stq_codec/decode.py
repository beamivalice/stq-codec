"""Reference STQ decoder: PAIR1 (W16/W18/16+18), SPEC1, and EXL3 (MCG/MUL1) baselines."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .hadamard import H128, HAD_DIM
from .tables import (
    MCG_MULT,
    MUL1_MULT,
    HashMaskRow,
    Pair1Row,
    lookup_table,
    pair1_row,
)

TILE: int = 16
TILE_VALUES: int = TILE * TILE  # 256


class Codebook(str, Enum):
    PAIR1 = "pair1"
    SPEC1 = "spec1"
    MCG = "mcg"
    MUL1 = "mul1"


class Window(str, Enum):
    W8 = "8"
    W9 = "9"
    W10 = "10"
    W11 = "11"
    W12 = "12"
    W13 = "13"
    W14 = "14"
    W15 = "15"
    W16 = "16"
    W18 = "18"
    W16_18 = "16+18"

    @classmethod
    def parse(cls, value: int | str | Window) -> Window:
        if isinstance(value, cls):
            return value
        s = str(value)
        for member in cls:
            if member.value == s:
                return member
        raise ValueError(f"unsupported window: {value!r}")

    def effective_for_rate(self, rate: Rate) -> Window:
        if self is Window.W16_18:
            return Window.W18 if rate.n >= 48 else Window.W16
        return self

    def bits(self) -> int:
        if self is Window.W16_18:
            raise ValueError("call effective_for_rate(rate) before bits() on 16+18 window")
        return int(self.value)

    def mask(self) -> int:
        return (1 << self.bits()) - 1


@dataclass(frozen=True, slots=True)
class Rate:
    """STQ fractional bitrate K = n/16 bpw, where n is the uint16 halfword count per 16x16 tile."""

    n: int

    def __post_init__(self) -> None:
        if self.n < 16 or self.n > 128 or self.n % 2 != 0:
            raise ValueError(f"tile rate n must be even in [16, 128], got {self.n}")

    @classmethod
    def from_k(cls, k: float) -> Rate:
        n_float = k * 16.0
        n = round(n_float)
        if abs(n_float - n) > 1e-9:
            raise ValueError(f"rate K={k} is not on the 1/16 bpw grid")
        return cls(n=n)

    @property
    def k(self) -> float:
        return self.n / 16.0

    @property
    def halfwords(self) -> int:
        return self.n

    @property
    def words(self) -> int:
        return self.n // 2

    @property
    def total_bits(self) -> int:
        return TILE * self.n

    def bit_end(self, t: int) -> int:
        """One past the last bit of weight t's codeword window: floor((t+1)*n/16)."""
        return ((t + 1) * self.n) >> 4

    def fresh_bits(self, t: int) -> int:
        return self.bit_end(t) - (0 if t == 0 else self.bit_end(t - 1))


def _build_tensor_core_perm() -> tuple[int, ...]:
    perm = [0] * TILE_VALUES
    for thread in range(32):
        row0 = (thread % 4) * 2
        row1 = row0 + 1
        row2 = row0 + 8
        row3 = row0 + 9
        col0 = thread // 4
        col1 = col0 + 8
        base = thread * 8
        perm[base + 0] = row0 * 16 + col0
        perm[base + 1] = row1 * 16 + col0
        perm[base + 2] = row2 * 16 + col0
        perm[base + 3] = row3 * 16 + col0
        perm[base + 4] = row0 * 16 + col1
        perm[base + 5] = row1 * 16 + col1
        perm[base + 6] = row2 * 16 + col1
        perm[base + 7] = row3 * 16 + col1
    return tuple(perm)


TENSOR_CORE_PERM: tuple[int, ...] = _build_tensor_core_perm()
_TENSOR_CORE_PERM_ARR = np.asarray(TENSOR_CORE_PERM, dtype=np.intp)


def f16_bits_to_f32(bits: int) -> float:
    return float(np.uint16(bits & 0xFFFF).view(np.float16).astype(np.float32))


def f32_to_f16_bits(value: float) -> int:
    return int(np.float32(value).astype(np.float16).view(np.uint16))


def rotl32(x: int, r: int) -> int:
    x &= 0xFFFFFFFF
    r &= 31
    if r == 0:
        return x
    return ((x << r) | (x >> (32 - r))) & 0xFFFFFFFF


def _half_sum_folded_u32(halves: int) -> int:
    lo = f16_bits_to_f32(halves & 0xFFFF)
    hi = f16_bits_to_f32((halves >> 16) & 0xFFFF)
    return f32_to_f16_bits(lo + hi)


def _half_sum_scaled_u32(halves: int, scale: int) -> int:
    s_bits = _half_sum_folded_u32(halves)
    return f32_to_f16_bits(f16_bits_to_f32(s_bits) * float(scale))


def _half_sum_vec(halves: np.ndarray, scale: int | None) -> np.ndarray:
    """Vectorized IEEE binary16 pair addition (and optional *scale), returning uint16 bit patterns."""
    h32 = np.asarray(halves, dtype=np.uint32)
    lo = (h32 & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
    hi = (h32 >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
    s_f16 = (lo + hi).astype(np.float16)
    if scale is None:
        return s_f16.view(np.uint16)
    return (s_f16.astype(np.float32) * np.float32(scale)).astype(np.float16).view(np.uint16)


def decode_pair1(codeword: int, row: Pair1Row, *, folded: bool = False) -> tuple[int, int]:
    """Decode one PAIR1 codeword into (w_{2j}, w_{2j+1}) as raw binary16 uint16 bit patterns.

    When ``folded=True``, returns the pre-scale weights ``w * 2^-12`` (exact exponent offset -12).
    """
    prod = ((codeword & 0xFFFFFFFF) * row.mult) & 0xFFFFFFFF
    h0 = prod & row.mask0
    h1 = rotl32(prod, row.rot) & row.mask1
    if folded:
        return (_half_sum_folded_u32(h0), _half_sum_folded_u32(h1))
    return (_half_sum_scaled_u32(h0, row.scale), _half_sum_scaled_u32(h1, row.scale))


def decode_pair1_vec(
    codewords: np.ndarray, row: Pair1Row, *, folded: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized PAIR1 decode returning ``(w0_bits, w1_bits)`` as ``uint16`` arrays."""
    cws = np.asarray(codewords, dtype=np.uint32)
    prod = np.asarray((cws.astype(np.uint64) * np.uint64(row.mult)) & np.uint64(0xFFFFFFFF), dtype=np.uint32)
    r = row.rot & 31
    if r == 0:
        rot = prod
    else:
        rot = (prod << np.uint32(r)) | (prod >> np.uint32(32 - r))
    scale = None if folded else row.scale
    w0 = _half_sum_vec(prod & np.uint32(row.mask0), scale)
    w1 = _half_sum_vec(rot & np.uint32(row.mask1), scale)
    return w0, w1


def decode_hash_mask(codeword: int, row: HashMaskRow, *, folded: bool = False) -> int:
    """Decode one SPEC1 codeword into raw binary16 uint16 bits."""
    prod = ((codeword & 0xFFFF) * row.mult) & 0xFFFFFFFF
    h = prod & row.mask
    return _half_sum_folded_u32(h) if folded else _half_sum_scaled_u32(h, row.scale)


def decode_mcg(codeword: int) -> int:
    """Reference EXL3 MCG scalar decode (raw binary16 uint16 bits)."""
    mixed = ((codeword & 0xFFFF) * MCG_MULT) & 0xFFFFFFFF
    pair = 0x3B603B60 ^ (mixed & 0x8FFF8FFF)
    return _half_sum_folded_u32(pair)


def decode_mul1(codeword: int) -> int:
    """Reference EXL3 MUL1 scalar decode (raw binary16 uint16 bits)."""
    mixed = ((codeword & 0xFFFF) * MUL1_MULT) & 0xFFFFFFFF
    byte_sum = (
        (mixed & 0xFF)
        + ((mixed >> 8) & 0xFF)
        + ((mixed >> 16) & 0xFF)
        + ((mixed >> 24) & 0xFF)
    )
    h = f16_bits_to_f32(0x6400 + byte_sum)
    inv = f16_bits_to_f32(0x1EEE)
    bias = f16_bits_to_f32(0xC931)
    return f32_to_f16_bits(h * inv + bias)


def _word_u32(words: np.ndarray, idx: int) -> int:
    return int(words[2 * idx]) | (int(words[2 * idx + 1]) << 16)


def unpack_tile(words: np.ndarray, rate: Rate) -> np.ndarray:
    """Extract all 256 tail-biting 16-bit codeword windows from a packed uint16[n] tile."""
    w = np.asarray(words, dtype=np.uint16)
    if w.shape != (rate.halfwords,):
        raise ValueError(f"expected uint16[{rate.halfwords}], got {w.shape}")
    word_count = rate.words
    total = rate.total_bits
    out = np.empty(TILE_VALUES, dtype=np.uint16)
    for pair_idx in range(128):
        e0 = rate.bit_end(2 * pair_idx)
        e1 = rate.bit_end(2 * pair_idx + 1)
        bit0 = e0 + total - 16
        bit2 = e1 + total
        index0 = bit0 // 32
        index1 = (bit2 - 1) // 32
        shift = (index1 + 1) * 32 - bit2
        merged = (_word_u32(w, index0 % word_count) << 32) | _word_u32(w, index1 % word_count)
        funnel = (merged >> shift) & 0xFFFFFFFF
        fresh = e1 - e0
        out[2 * pair_idx] = (funnel >> fresh) & 0xFFFF
        out[2 * pair_idx + 1] = funnel & 0xFFFF
    return out


def unpack_pair1_w18(words: np.ndarray, rate: Rate) -> np.ndarray:
    """Extract the 128 odd-indexed 18-bit PAIR1 codeword windows from a uint16[n] tile."""
    w = np.asarray(words, dtype=np.uint16)
    if w.shape != (rate.halfwords,):
        raise ValueError(f"expected uint16[{rate.halfwords}], got {w.shape}")
    word_count = rate.words
    out = np.empty(128, dtype=np.uint32)
    for j in range(128):
        end = rate.bit_end(2 * j + 1)
        last = (end - 1) // 32
        prev = word_count - 1 if last == 0 else last - 1
        merged = (_word_u32(w, prev) << 32) | _word_u32(w, last)
        shift = 32 * (last + 1) - end
        out[j] = (merged >> shift) & 0x3FFFF
    return out


def _resolve_pair1(
    rate: Rate, window: Window | int | str | None, table: str | None
) -> tuple[Window, Pair1Row]:
    """Choose the same effective window and row for encoding, decoding and INT8."""
    name = "pair1-v2" if table is None else table
    if window is None:
        window = lookup_table(name).default_window
    requested = Window.parse(window)
    if name == "pair1-w18-v3":
        if requested is not Window.W18:
            raise ValueError("pair1-w18-v3 requires window=18")
        return requested, pair1_row(rate.n, table=name)
    win = requested.effective_for_rate(rate)
    # Only v1 has W16 rows at K3..4. Keep the original narrow-window decoder too.
    if table is None and (win.bits() < 16 or (win is Window.W16 and rate.n >= 48)):
        name = "pair1-w16-v1"
    row = pair1_row(rate.n, table=name)
    if win is Window.W18:
        if rate.n < 44:
            raise ValueError(f"PAIR1-W18 requires n >= 44, got n={rate.n}")
    elif name == "pair1-v2" and (win is not Window.W16 or rate.n >= 48):
        raise ValueError(f"pair1-v2 requires W16 at n=16..46 or W18 at n=44..80, got W{win.bits()}, n={rate.n}")
    return win, row


def decode_tile(
    words: np.ndarray,
    rate: Rate | int,
    *,
    codebook: Codebook | str = Codebook.PAIR1,
    window: Window | int | str | None = None,
    table: str | None = None,
    folded: bool = False,
    as_float: bool = False,
) -> np.ndarray:
    """Decode a single packed 16x16 tile (`uint16[n]`) into row-major `(16, 16)` weights.

    PAIR1 defaults to ``pair1-v2`` with W18 from K3. Use ``pair1-w18-v3`` for W18 at K2..5.
    Returns raw binary16 ``uint16`` bit patterns by default, or ``float16`` when ``as_float=True``.
    """
    r = rate if isinstance(rate, Rate) else Rate(rate)
    cb = Codebook(codebook)
    out = np.empty(TILE_VALUES, dtype=np.uint16)

    if cb is Codebook.PAIR1:
        win, row = _resolve_pair1(r, window, table)
        if win is Window.W18:
            cws = unpack_pair1_w18(words, r)
        else:
            cws = unpack_tile(words, r)[1::2].astype(np.uint32) & np.uint32(win.mask())
        w0, w1 = decode_pair1_vec(cws, row, folded=folded)
        out[_TENSOR_CORE_PERM_ARR[0::2]] = w0
        out[_TENSOR_CORE_PERM_ARR[1::2]] = w1
    else:
        win = Window.parse(Window.W16 if window is None else window).effective_for_rate(r)
        if win is Window.W18:
            raise ValueError("W18 window is only valid for PAIR1")
        cws = unpack_tile(words, r).astype(np.uint32) & np.uint32(win.mask())
        if cb is Codebook.SPEC1:
            tbl_name = table or f"spec1-w{win.bits()}"
            tbl = lookup_table(tbl_name)
            if tbl.codebook != cb.value:
                raise ValueError(f"table {tbl_name!r} is for {tbl.codebook}, not {cb.value}")
            hm = tbl.row_for_n(r.n)
            if not isinstance(hm, HashMaskRow):
                raise ValueError(f"table {tbl_name!r} has no row for n={r.n}")
            prod = np.asarray((cws.astype(np.uint64) * np.uint64(hm.mult)) & np.uint64(0xFFFFFFFF), dtype=np.uint32)
            dec = _half_sum_vec(prod & np.uint32(hm.mask), None if folded else hm.scale)
            out[_TENSOR_CORE_PERM_ARR] = dec
        elif cb is Codebook.MCG:
            if folded:
                raise ValueError("folded=True applies only to hash-mask/PAIR1 codebooks")
            dec = np.array([decode_mcg(int(c)) for c in cws], dtype=np.uint16)
            out[_TENSOR_CORE_PERM_ARR] = dec
        elif cb is Codebook.MUL1:
            if folded:
                raise ValueError("folded=True applies only to hash-mask/PAIR1 codebooks")
            dec = np.array([decode_mul1(int(c)) for c in cws], dtype=np.uint16)
            out[_TENSOR_CORE_PERM_ARR] = dec
        else:
            raise ValueError(f"unsupported codebook: {cb}")

    mat = out.reshape(TILE, TILE)
    return mat.view(np.float16) if as_float else mat


def to_pair_major(trellis_pack: np.ndarray) -> np.ndarray:
    """Convert `[..., IT, OT, n]` pack-order tiles to `[..., OT/2, IT, 2, n]` pair-major order."""
    arr = np.asarray(trellis_pack, dtype=np.uint16)
    *lead, it, ot, n = arr.shape
    if ot % 2 != 0:
        raise ValueError(f"pair_major requires even out_tiles (OT), got {ot}")
    reshaped = arr.reshape(*lead, it, ot // 2, 2, n)
    axes = list(range(len(lead))) + [len(lead) + 1, len(lead), len(lead) + 2, len(lead) + 3]
    return np.ascontiguousarray(np.transpose(reshaped, axes))


def from_pair_major(trellis_pm: np.ndarray) -> np.ndarray:
    """Invert ``to_pair_major``: `[..., OT/2, IT, 2, n]` -> `[..., IT, OT, n]`."""
    arr = np.asarray(trellis_pm, dtype=np.uint16)
    *lead, ot2, it, two, n = arr.shape
    if two != 2:
        raise ValueError(f"expected pair axis of size 2, got {two}")
    axes = list(range(len(lead))) + [len(lead) + 1, len(lead), len(lead) + 2, len(lead) + 3]
    return np.ascontiguousarray(np.transpose(arr, axes).reshape(*lead, it, ot2 * 2, n))


def reconstruct_inner(
    trellis: np.ndarray,
    rate: Rate | int,
    *,
    codebook: Codebook | str = Codebook.PAIR1,
    window: Window | int | str | None = None,
    table: str | None = None,
) -> np.ndarray:
    """Decode a full `[IT, OT, n]` trellis tensor into inner FP16 weights `[IT*16, OT*16]` (uint16 bits)."""
    arr = np.asarray(trellis, dtype=np.uint16)
    it, ot, n = arr.shape
    r = rate if isinstance(rate, Rate) else Rate(rate)
    if n != r.halfwords:
        raise ValueError(f"trellis last dim {n} != rate halfwords {r.halfwords}")
    out = np.empty((it * TILE, ot * TILE), dtype=np.uint16)
    for tk in range(it):
        for tn in range(ot):
            out[tk * TILE : (tk + 1) * TILE, tn * TILE : (tn + 1) * TILE] = decode_tile(
                arr[tk, tn], r, codebook=codebook, window=window, table=table
            )
    return out


def _bento_h128(block: np.ndarray) -> np.ndarray:
    """Match Bento's FP32 multiply and add order when rebuilding public weights."""
    # The fast butterfly sums terms in a different order and can flip an FP16 rounding bit.
    result = np.zeros_like(block)
    for k in range(HAD_DIM):
        result += block[:, k, None] * H128[k]
    return result


def reconstruct_public(
    trellis: np.ndarray,
    suh: np.ndarray,
    svh: np.ndarray,
    rate: Rate | int,
    *,
    codebook: Codebook | str = Codebook.PAIR1,
    window: Window | int | str | None = None,
    table: str | None = None,
) -> np.ndarray:
    """Reconstruct public-space FP16 weights `W = diag(suh) H128 W_inner H128 diag(svh)`."""
    inner_bits = reconstruct_inner(trellis, rate, codebook=codebook, window=window, table=table)
    w = inner_bits.view(np.float16).astype(np.float32)
    in_features, out_features = w.shape
    if in_features % HAD_DIM != 0 or out_features % HAD_DIM != 0:
        raise ValueError(f"dimensions must be multiples of {HAD_DIM}, got {w.shape}")
    suh_f32 = np.asarray(suh, dtype=np.float16).astype(np.float32)
    svh_f32 = np.asarray(svh, dtype=np.float16).astype(np.float32)

    # Column-wise H128 in blocks of 128 rows
    for r0 in range(0, in_features, HAD_DIM):
        block = w[r0 : r0 + HAD_DIM, :]
        w[r0 : r0 + HAD_DIM, :] = _bento_h128(block.T).T
    # Row-wise H128 in blocks of 128 cols
    for c0 in range(0, out_features, HAD_DIM):
        w[:, c0 : c0 + HAD_DIM] = _bento_h128(w[:, c0 : c0 + HAD_DIM])
        w[:, c0 : c0 + HAD_DIM] *= suh_f32[:, None] * svh_f32[None, c0 : c0 + HAD_DIM]
    return w.astype(np.float16)
