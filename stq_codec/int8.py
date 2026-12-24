"""Direct zero-clamp, zero-BF16 algebraic INT8 transcode for STQ codebooks."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import numpy as np

from .decode import (
    Codebook,
    Rate,
    Window,
    decode_hash_mask,
    decode_mcg,
    decode_mul1,
    decode_pair1_vec,
    f16_bits_to_f32,
)
from .tables import HashMaskRow, Pair1Row, lookup_table, pair1_row

# Binary16 magic biases:
#   0x3600 = 0.375h = 1536 * 2^-12 (ULP = 2^-12, folded path)
#   0x6600 = 1536.0h               (ULP = 1.0, unfolded path)
FOLDED_MAGIC_BIAS_BITS: int = 0x3600
UNFOLDED_MAGIC_BIAS_BITS: int = 0x6600
_MAX_F16: float = 65504.0


@dataclass(frozen=True, slots=True)
class Int8WeightScale:
    """Fixed codebook-derived quantization multiplier and unbiased FP32 dequant scale."""

    inv_sw_h_bits: int
    sw_f32: float

    @property
    def inv_sw_h(self) -> np.float16:
        return np.uint16(self.inv_sw_h_bits).view(np.float16)


def pair1_mask_ceiling(row: Pair1Row) -> float:
    """Exact O(1) bitmask magnitude ceiling ``max(|h_lo + h_hi|) * scale`` for a PAIR1 row.

    Proved exact over all 2^18 W18 states and bit-identical for ``inv_sw_h_bits`` across
    all 21 PAIR1 rates (W16, W18, and 16+18).
    """
    scale_h = np.float16(row.scale)
    m0_lo = np.uint16(row.mask0 & 0x7FFF).view(np.float16)
    m0_hi = np.uint16((row.mask0 >> 16) & 0x7FFF).view(np.float16)
    m1_lo = np.uint16(row.mask1 & 0x7FFF).view(np.float16)
    m1_hi = np.uint16((row.mask1 >> 16) & 0x7FFF).view(np.float16)
    c0 = float(np.float32((m0_lo + m0_hi) * scale_h))
    c1 = float(np.float32((m1_lo + m1_hi) * scale_h))
    return max(c0, c1)


def int8_weight_scale_from_max_abs(mx: float) -> Int8WeightScale:
    """Convert max weight magnitude ``mx`` into ``(inv_sw_h_bits, sw_f32)``."""
    if np.isfinite(mx) and mx > 0.0:
        inv_f64 = min(127.0 / float(mx), _MAX_F16)
    else:
        inv_f64 = _MAX_F16
    inv_h = np.float16(inv_f64)
    inv_bits = int(inv_h.view(np.uint16))
    sw_f32 = float(np.float32(1.0) / np.float32(inv_h))
    return Int8WeightScale(inv_sw_h_bits=inv_bits, sw_f32=sw_f32)


def int8_weight_scale(
    codebook: Codebook | str,
    rate: Rate | int,
    *,
    window: Window | int | str = Window.W16,
    table: str | None = None,
) -> Int8WeightScale:
    """Return the exact algebraic INT8 quantization scale for ``(codebook, rate, window)``."""
    r = rate if isinstance(rate, Rate) else Rate(rate)
    cb = Codebook(codebook)
    win = Window.parse(window).effective_for_rate(r)

    if cb is Codebook.PAIR1:
        row = pair1_row(r.n)
        if win in (Window.W16, Window.W18):
            return int8_weight_scale_from_max_abs(max(pair1_mask_ceiling(row), 1e-6))
        cws = np.arange(1 << win.bits(), dtype=np.uint32)
        w0, w1 = decode_pair1_vec(cws, row)
        mx = max(
            float(np.abs(w0.view(np.float16).astype(np.float32)).max()),
            float(np.abs(w1.view(np.float16).astype(np.float32)).max()),
        )
        return int8_weight_scale_from_max_abs(max(mx, 1e-6))

    limit = 1 << win.bits()
    if cb is Codebook.SPEC1:
        tbl_name = table or f"spec1-w{win.bits()}"
        tbl = lookup_table(tbl_name)
        hm = tbl.row_for_n(r.n)
        if not isinstance(hm, HashMaskRow):
            raise ValueError(f"table {tbl_name!r} has no row for n={r.n}")
        cws = np.arange(limit, dtype=np.uint64)
        prod = ((cws * np.uint64(hm.mult)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        h = prod & np.uint32(hm.mask)
        lo = (h & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float32)
        hi = (h >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float32)
        w = ((lo + hi).astype(np.float16).astype(np.float32) * np.float32(hm.scale)).astype(np.float16)
        mx = float(np.abs(w.astype(np.float32)).max())
    elif cb is Codebook.MCG:
        mx = max(abs(f16_bits_to_f32(decode_mcg(cw))) for cw in range(limit))
    elif cb is Codebook.MUL1:
        mx = max(abs(f16_bits_to_f32(decode_mul1(cw))) for cw in range(limit))
    else:
        raise ValueError(f"unsupported codebook: {cb}")
    return int8_weight_scale_from_max_abs(max(mx, 1e-6))


def _f16_fma_bits_exact(a_bits: np.ndarray, b_bits: int, c_bits: int) -> np.ndarray:
    """Exact IEEE-754 binary16 fused multiply-add ``fma(a, b, c)`` (single RNE rounding).

    Because binary16 operands have 11-bit significands, the exact product ``a * b`` has at
    most 22 bits of significand; for finite binary16 operands near the magic bias
    (``0x3600 = 0.375h`` or ``0x6600 = 1536.0h``), the exact sum ``a * b + c`` fits
    without loss in IEEE binary64 (53-bit significand) before a single RNE cast to binary16.
    """
    a_f64 = np.asarray(a_bits, dtype=np.uint16).view(np.float16).astype(np.float64)
    b_f64 = np.float64(np.uint16(b_bits).view(np.float16))
    c_f64 = np.float64(np.uint16(c_bits).view(np.float16))
    return (a_f64 * b_f64 + c_f64).astype(np.float16).view(np.uint16)


def f16_fma_bits_rational(a_bits: int, b_bits: int, c_bits: int) -> int:
    """Arbitrary-precision reference binary16 FMA (exact rational arithmetic + RNE)."""
    a = Fraction.from_float(float(np.uint16(a_bits).view(np.float16)))
    b = Fraction.from_float(float(np.uint16(b_bits).view(np.float16)))
    c = Fraction.from_float(float(np.uint16(c_bits).view(np.float16)))
    exact = a * b + c
    if exact == 0:
        return 0
    neg = exact < 0
    mag = -exact if neg else exact
    # Check normal/subnormal binary16 grid
    # Subnormal step is 2^-24
    if mag < Fraction(1, 1 << 14):
        scaled = mag * (1 << 24)
        q = _round_nearest_even(scaled)
        if q == 0:
            return 0x8000 if neg else 0
        if q == 1024:
            return (0x8000 if neg else 0) | (1 << 10)
        return (0x8000 if neg else 0) | q
    # Find floor(log2(mag))
    num, den = mag.numerator, mag.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    # Scaled mantissa in [1024, 2048)
    shift = 10 - e
    scaled = mag * (1 << shift) if shift >= 0 else mag / (1 << (-shift))
    m = _round_nearest_even(scaled)
    if m == 2048:
        m = 1024
        e += 1
    if e > 15:
        return (0x8000 if neg else 0) | 0x7C00
    return (0x8000 if neg else 0) | ((e + 15) << 10) | (m - 1024)


def _round_nearest_even(x: Fraction) -> int:
    q, rem = divmod(x.numerator, x.denominator)
    twice = rem * 2
    if twice > x.denominator:
        return q + 1
    if twice < x.denominator:
        return q
    return q + 1 if (q & 1) else q


def folded_fma_i8(
    folded_w_bits: np.ndarray, inv_sw_h_bits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Direct folded INT8 transcode: ``fma(w_folded, inv_sw_h, 0.375h)`` -> ``(q_i8, biased_u16)``.

    For every STQ PAIR1/SPEC1 codeword under its algebraic scale ``inv_sw_h``, ``biased_u16``
    lands strictly inside ``[0x3581, 0x367F]`` (zero clamping, zero wraparound), and its low
    8 bits are the exact two's-complement signed ``int8`` in ``[-127, +127]``.
    """
    biased = _f16_fma_bits_exact(folded_w_bits, inv_sw_h_bits, FOLDED_MAGIC_BIAS_BITS)
    q_i8 = (biased & np.uint16(0xFF)).astype(np.uint8).view(np.int8)
    return q_i8, biased


def unfolded_fma_i8(
    w_bits: np.ndarray, inv_sw_h_bits: int
) -> tuple[np.ndarray, np.ndarray]:
    """Unfolded INT8 transcode: ``fma(w, inv_sw_h, 1536.0h)`` -> ``(q_i8, biased_u16)``."""
    biased = _f16_fma_bits_exact(w_bits, inv_sw_h_bits, UNFOLDED_MAGIC_BIAS_BITS)
    q_i8 = (biased & np.uint16(0xFF)).astype(np.uint8).view(np.int8)
    return q_i8, biased


def pack_i8_4(a0_bits: int, a1_bits: int, b0_bits: int, b1_bits: int) -> int:
    """Pack low bytes of four biased FP16 words into one uint32 (Metal ``nax_pack_i8_4``)."""
    return (
        (a0_bits & 0xFF)
        | ((a1_bits & 0xFF) << 8)
        | ((b0_bits & 0xFF) << 16)
        | ((b1_bits & 0xFF) << 24)
    )


def dequant_i8(q_i8: np.ndarray, scale: Int8WeightScale) -> np.ndarray:
    """Dequantize signed int8 weights back to FP32 using ``scale.sw_f32``."""
    return np.asarray(q_i8, dtype=np.int8).astype(np.float32) * np.float32(scale.sw_f32)
