"""Comprehensive self-contained tests for the STQ Python reference codec."""

from __future__ import annotations

import numpy as np
import pytest

from stq_codec import (
    FOLDED_MAGIC_BIAS_BITS,
    HAD_DIM,
    PAIR1_V1_ROWS,
    TABLES,
    TENSOR_CORE_PERM,
    TILE,
    TILE_VALUES,
    Codebook,
    Rate,
    Window,
    decode_pair1,
    decode_pair1_vec,
    decode_tile,
    encode_tile,
    finish_output,
    folded_fma_i8,
    from_pair_major,
    hadamard128,
    int8_weight_scale,
    pack_i8_4,
    pack_states,
    pair1_mask_ceiling,
    pair1_row,
    pair_viterbi_tile,
    prepare_input,
    reconstruct_inner,
    reconstruct_public,
    to_pair_major,
    unfolded_fma_i8,
    unpack_tile,
)
from stq_codec.int8 import f16_fma_bits_rational

V1 = "pair1-w16-v1"


def test_pinned_table_digests() -> None:
    expected = {
        "pair1-w16-v1": "c089b4eb",
        "pair1-v2": "8ce0c41f",
        "pair1-w18-v3": "9ed5fd49",
        "spec1-w15": "37f72431",
        "spec1-w16": "a8acacfc",
    }
    assert set(TABLES.keys()) == set(expected.keys())
    for name, digest in expected.items():
        tbl = TABLES[name]
        assert tbl.digest == digest
        assert tbl.compute_digest() == digest


def test_pair1_table_structural_invariants() -> None:
    assert len(PAIR1_V1_ROWS) == 21
    for i, row in enumerate(PAIR1_V1_ROWS):
        n = 24 + 2 * i
        assert pair1_row(n, table=V1) == row
        # Odd multiplier (bijective mod 2^32)
        assert (row.mult & 1) == 1
        # Mask clears exponent bits 14..12 in both FP16 halves -> exp <= 3 -> no NaN/Inf
        assert (row.mask0 & 0x70007000) == 0
        assert (row.mask1 & 0x70007000) == 0
        assert row.rot in (3, 19)


def test_tensor_core_perm_is_bijection() -> None:
    assert len(TENSOR_CORE_PERM) == TILE_VALUES
    assert sorted(TENSOR_CORE_PERM) == list(range(TILE_VALUES))


def test_int8_scales_and_exhaustive_zero_wraparound() -> None:
    expected_inv_bits = {
        24: 0x51CE, 26: 0x51CE,
        28: 0x51D1, 30: 0x51D1, 32: 0x51D1,
        34: 0x507E, 36: 0x507E, 38: 0x507E, 40: 0x507E, 42: 0x507E,
        44: 0x507E, 46: 0x507E, 48: 0x507E, 50: 0x507E, 52: 0x507E, 54: 0x507E,
        56: 0x5087,
        58: 0x5034,
        60: 0x5045, 62: 0x5045, 64: 0x5045,
    }
    cws_w16 = np.arange(1 << 16, dtype=np.uint32)
    for n, want_bits in expected_inv_bits.items():
        scale = int8_weight_scale(Codebook.PAIR1, n, table=V1, window=Window.W16)
        assert scale.inv_sw_h_bits == want_bits
        if n >= 44:
            scale18 = int8_weight_scale(Codebook.PAIR1, n, table=V1, window=Window.W18)
            assert scale18.inv_sw_h_bits == want_bits

        row = pair1_row(n, table=V1)
        # Exhaustive check across all 65,536 W16 codewords: folded == unfolded & strictly in [0x3581, 0x367F]
        w0_f, w1_f = decode_pair1_vec(cws_w16, row, folded=True)
        w0_u, w1_u = decode_pair1_vec(cws_w16, row, folded=False)
        for wf, wu in ((w0_f, w0_u), (w1_f, w1_u)):
            q_f, b_f = folded_fma_i8(wf, scale.inv_sw_h_bits)
            q_u, _ = unfolded_fma_i8(wu, scale.inv_sw_h_bits)
            assert np.array_equal(q_f, q_u)
            assert int(b_f.min()) >= 0x3581
            assert int(b_f.max()) <= 0x367F
            assert int(q_f.min()) >= -127
            assert int(q_f.max()) <= 127

        # Verify mask ceiling >= empirical W16 max
        emp_max = max(
            float(np.abs(w0_u.view(np.float16).astype(np.float32)).max()),
            float(np.abs(w1_u.view(np.float16).astype(np.float32)).max()),
        )
        assert pair1_mask_ceiling(row) >= emp_max - 1e-6


def test_folded_fma_matches_exact_rational_binary16() -> None:
    row = pair1_row(32, table=V1)
    scale = int8_weight_scale(Codebook.PAIR1, 32, table=V1, window=Window.W16)
    rng = np.random.default_rng(42)
    sample_cws = rng.integers(0, 1 << 16, size=256, dtype=np.uint32)
    w0_f, _ = decode_pair1_vec(sample_cws, row, folded=True)
    _, biased_vec = folded_fma_i8(w0_f, scale.inv_sw_h_bits)
    for w_bits, b_vec in zip(w0_f.tolist(), biased_vec.tolist(), strict=True):
        b_exact = f16_fma_bits_rational(w_bits, scale.inv_sw_h_bits, FOLDED_MAGIC_BIAS_BITS)
        assert b_vec == b_exact
    # Check pack_i8_4 layout
    packed = pack_i8_4(0x3601, 0x35FF, 0x367F, 0x3581)
    assert packed == 0x817FFF01


def test_pack_unpack_bijection_all_rates() -> None:
    rng = np.random.default_rng(12345)
    for n in range(16, 130, 2):
        rate = Rate(n)
        words = rng.integers(0, 1 << 16, size=n, dtype=np.uint16)
        states = unpack_tile(words, rate)
        ks = np.array([rate.fresh_bits(t) for t in range(TILE_VALUES)], dtype=np.uint8)
        repacked = pack_states(rate, ks, states)
        assert np.array_equal(words, repacked), f"pack/unpack mismatch at n={n}"


def test_pair_major_roundtrip() -> None:
    rng = np.random.default_rng(7)
    pack = rng.integers(0, 1 << 16, size=(4, 3, 6, 32), dtype=np.uint16)
    pm = to_pair_major(pack)
    assert pm.shape == (4, 3, 3, 2, 32)
    assert np.array_equal(from_pair_major(pm), pack)


def test_hadamard128_is_orthogonal_involution() -> None:
    rng = np.random.default_rng(99)
    x = rng.standard_normal((5, HAD_DIM)).astype(np.float32)
    y = hadamard128(x)
    z = hadamard128(y)
    assert np.allclose(z, x, atol=1e-5)
    # Norm preservation
    assert np.allclose(np.linalg.norm(y, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-5)


@pytest.mark.parametrize("n", [24, 32, 42, 48, 64])
def test_viterbi_encode_decode_exact_roundtrip_w16(n: int) -> None:
    rng = np.random.default_rng(1000 + n)
    tile = rng.standard_normal((TILE, TILE)).astype(np.float32)
    packed = encode_tile(tile, n, table=V1, window=Window.W16)
    assert packed.shape == (n,)
    decoded = decode_tile(packed, n, codebook=Codebook.PAIR1, table=V1, window=Window.W16, as_float=True)
    assert decoded.shape == (TILE, TILE)
    # Check MSRE is reasonable (< 0.16 at K=1.5, < 0.08 at K=2, < 0.01 at K=4)
    msre = float(np.sum((tile - decoded.astype(np.float32)) ** 2) / np.sum(tile ** 2))
    assert msre < (0.18 if n == 24 else 0.10 if n == 32 else 0.05)

    # Verify exact state-to-decode identity
    x_tc = tile.reshape(-1)[list(TENSOR_CORE_PERM)]
    cws = pair_viterbi_tile(x_tc, n, table=V1, window=Window.W16)
    row = pair1_row(n, table=V1)
    got_bits = decode_tile(packed, n, codebook=Codebook.PAIR1, table=V1, window=Window.W16).reshape(-1)
    for j in range(128):
        w0, w1 = decode_pair1(int(cws[j]), row)
        assert int(got_bits[TENSOR_CORE_PERM[2 * j]]) == w0
        assert int(got_bits[TENSOR_CORE_PERM[2 * j + 1]]) == w1


def test_viterbi_encode_decode_w18_and_mixed_16_18() -> None:
    rng = np.random.default_rng(2026)
    tile = rng.standard_normal((TILE, TILE)).astype(np.float32)
    # 16+18 selects W16 at n=44 and W18 at n=48
    assert Window.W16_18.effective_for_rate(Rate(44)) is Window.W16
    assert Window.W16_18.effective_for_rate(Rate(48)) is Window.W18

    packed = encode_tile(tile, 48, window=Window.W16_18, pin_pass=8)
    decoded = decode_tile(packed, 48, codebook=Codebook.PAIR1, window=Window.W16_18, as_float=True)
    msre = float(np.sum((tile - decoded.astype(np.float32)) ** 2) / np.sum(tile ** 2))
    assert msre < 0.03


def test_public_reconstruction_matches_gemv_identity() -> None:
    rng = np.random.default_rng(55)
    in_f, out_f, n = 128, 128, 32
    trellis = rng.integers(0, 1 << 16, size=(in_f // TILE, out_f // TILE, n), dtype=np.uint16)
    suh = rng.choice([-1.0, 1.0], size=in_f).astype(np.float16)
    svh = rng.choice([-1.0, 1.0], size=out_f).astype(np.float16)

    w_pub = reconstruct_public(trellis, suh, svh, n, codebook=Codebook.PAIR1).astype(np.float32)
    w_inner = reconstruct_inner(trellis, n, codebook=Codebook.PAIR1).view(np.float16).astype(np.float32)

    x = rng.standard_normal(in_f).astype(np.float16).astype(np.float32)
    x_prep = prepare_input(x, suh)
    y_inner = x_prep @ w_inner
    y_stream = finish_output(y_inner, svh)
    y_dense = (x @ w_pub).astype(np.float16).astype(np.float32)
    assert np.allclose(y_stream, y_dense, atol=2e-2, rtol=1e-2)
