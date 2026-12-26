"""PAIR1 table selection, bitstream compatibility and full-width search."""

import hashlib

import numpy as np
import pytest

from stq_codec import (
    PAIR1_ROWS,
    TENSOR_CORE_PERM,
    Rate,
    decode_pair1_vec,
    decode_tile,
    encode_tile,
    expand_scalar,
    folded_fma_i8,
    int8_weight_scale,
    ksteps,
    lookup_table,
    pack_states,
    pair1_mask_ceiling,
    pair1_row,
    pair_viterbi_tile,
    reconstruct_inner,
    reconstruct_public,
    unfolded_fma_i8,
    unpack_tile,
)
from stq_codec.decode import unpack_pair1_w18

V1 = "pair1-w16-v1"
V2 = "pair1-v2"
V3 = "pair1-w18-v3"
AUTO = "16+18"


def test_table_coverage_and_unchanged_middle() -> None:
    table = lookup_table(V2)
    assert table.rate_ns() == tuple(range(16, 82, 2))
    for n in table.rate_ns():
        row = pair1_row(n, table=V2)
        assert row == table.row_for_n(n) == pair1_row(n) == PAIR1_ROWS[(n - 16) // 2]
        assert row.mult & 1
        assert (row.mask0 | row.mask1) & 0x70007000 == 0
        assert row.rot in (3, 19)
        assert row.scale == 4096
        if 24 <= n <= 64:
            assert (row == pair1_row(n, table=V1)) == (26 <= n <= 46)


@pytest.mark.parametrize("n, window, digest", [
    (24, 16, "0bd1c92b1906c9fe698b537b9df578e2adbfc255e36ce1ec35bc37fa1c57e824"),
    (64, 18, "40d34c2a52f9affc0bbf8d6a5d07ffa39d20b4f375c5dbd300b17d68435aac33"),
])
def test_v1_packed_bytes(n: int, window: int, digest: str) -> None:
    # Captured from the original Python encoder at 6a78dbb.
    tile = np.random.default_rng(444).standard_normal((16, 16)).astype(np.float32)
    packed = encode_tile(tile, n, window=window, table=V1)
    assert hashlib.sha256(packed.astype("<u2").tobytes()).hexdigest() == digest
    legacy = decode_tile(packed, n, window=window, table=V1)
    assert not np.array_equal(legacy, decode_tile(packed, n))


@pytest.mark.parametrize("n, window, table", [
    (16, 16, V1), (66, 18, V1), (24, 16, "spec1-w16"),
    (30, 18, V3), (82, 18, V3), (32, 16, V3), (48, AUTO, V3), (40, 18, V1),
    (16, 14, V2), (42, 18, V2), (48, 16, V2), (82, AUTO, V2),
])
def test_incompatible_tables_and_windows(n, window, table) -> None:
    with pytest.raises(ValueError):
        encode_tile(np.zeros((16, 16)), n, window=window, table=table)
    with pytest.raises(ValueError):
        decode_tile(np.zeros(n, dtype=np.uint16), n, window=window, table=table)
    with pytest.raises(ValueError):
        int8_weight_scale("pair1", n, window=window, table=table)


def test_no_implicit_table_fallback() -> None:
    with pytest.raises(KeyError):
        decode_tile(np.zeros(24, dtype=np.uint16), 24, table="pair1-unknown")


def test_int8_on_all_searched_rows() -> None:
    expected = {
        16: 0x527F, 18: 0x52DC, 20: 0x52DC, 22: 0x5283, 24: 0x523C,
        48: 0x506B, 50: 0x5045, 52: 0x5045, 54: 0x5045, 56: 0x504C, 58: 0x503F,
        60: 0x5045, 62: 0x5043, 64: 0x5043, 66: 0x503D, 68: 0x5043, 70: 0x5034,
        72: 0x5034, 74: 0x5034, 76: 0x5034, 78: 0x5034, 80: 0x5040,
    }
    checked = set()
    for n, bits in expected.items():
        assert int8_weight_scale("pair1", n, window=AUTO, table=V2).inv_sw_h_bits == bits
        row = pair1_row(n, table=V2)
        width = 16 if n < 48 else 18
        if (row, width) in checked:
            continue
        checked.add((row, width))
        cws = np.arange(1 << width, dtype=np.uint32)
        folded = decode_pair1_vec(cws, row, folded=True)
        weights = decode_pair1_vec(cws, row)
        assert max(np.abs(w.view(np.float16)).max() for w in weights) == pair1_mask_ceiling(row)
        for f, w in zip(folded, weights, strict=True):
            q, biased = folded_fma_i8(f, bits)
            assert np.array_equal(q, unfolded_fma_i8(w, bits)[0])
            assert int(biased.min()) >= 0x3581 and int(biased.max()) <= 0x367F


@pytest.mark.parametrize("n", [16, 22, 24, 46, 48, 66, 74, 80])
def test_search_preserves_every_codeword(n: int) -> None:
    rate = Rate(n)
    width = 16 if n < 48 else 18
    tile = np.random.default_rng(n).standard_normal((16, 16)).astype(np.float32)
    x_tc = tile.ravel()[list(TENSOR_CORE_PERM)]
    cws = pair_viterbi_tile(x_tc, rate, table=V2, window=AUTO, pin_pass=8)
    states, ks = expand_scalar(rate, cws)
    packed = pack_states(rate, ks, states)
    if width == 18:
        assert np.array_equal(unpack_pair1_w18(packed, rate), cws)
    else:
        assert np.array_equal(unpack_tile(packed, rate)[1::2], cws)
    if n > 64:
        assert any(int(cw) >> (width - ksteps(rate)[(j + 1) % 8]) > 255 for j, cw in enumerate(cws))

    bits = decode_tile(packed, n, window=width, table=V2)
    expected = np.column_stack(decode_pair1_vec(cws, pair1_row(n, table=V2)))
    assert np.array_equal(bits.ravel()[list(TENSOR_CORE_PERM)], expected.ravel())
    assert np.array_equal(bits, reconstruct_inner(packed[None, None], n, window=AUTO, table=V2))
    mse = np.mean((tile - bits.view(np.float16)) ** 2)
    assert mse < (0.4 if n < 24 else 0.2 if n < 48 else 0.04)


def test_v2_encoder_uses_auto_window() -> None:
    tile = np.random.default_rng(24).standard_normal((16, 16)).astype(np.float32)
    packed = encode_tile(tile, 80)
    decoded = decode_tile(packed, 80, window=18, table=V2, as_float=True)
    assert np.mean((tile - decoded) ** 2) < 0.005


@pytest.mark.parametrize("n", range(16, 82, 2))
def test_default_table_and_explicit_w16(n: int) -> None:
    packed = np.random.default_rng(n).integers(0, 1 << 16, size=n, dtype=np.uint16)
    width = 16 if n < 48 else 18
    expected = decode_tile(packed, n, table=V2, window=width)
    assert np.array_equal(decode_tile(packed, n), expected)
    assert int8_weight_scale("pair1", n) == int8_weight_scale("pair1", n, table=V2, window=width)
    if 48 <= n <= 64:
        w16 = decode_tile(packed, n, window=16)
        assert np.array_equal(w16, decode_tile(packed, n, table=V1))
        assert not np.array_equal(w16, expected)


@pytest.mark.parametrize("n, table, expected", [
    (24, V1, "f73dd48ac8af591fbdcec0fa891460d96948ce7d91280dc4954aec16bbad8319"),
    (80, V2, "76565fd589304c0226bbe6d20cfe9ec9bbc06c5e2415fc7ff05ab120ce217071"),
])
def test_bento_reconstruction(n: int, table: str, expected: str) -> None:
    # Hash of Bento's f16 dequant output in [in, out] order.
    packed = (np.arange(64 * n, dtype=np.uint32) * 0x1F97 + 17).astype(np.uint16).reshape(8, 8, n)
    suh = (np.arange(128, dtype=np.float32) / 64 - 1).astype(np.float16)
    svh = 1 + suh[::-1]
    decoded = reconstruct_public(packed, suh, svh, n, table=table)
    digest = hashlib.sha256(decoded.astype("<f2").tobytes()).hexdigest()
    assert digest == expected


@pytest.mark.parametrize("n, spike", [(16, 270.0), (24, -270.0), (48, np.nan), (74, np.inf), (80, -np.inf)])
def test_one_outlier_preserves_the_other_weights(n: int, spike: float) -> None:
    tile = np.random.default_rng(n).standard_normal((16, 16)).astype(np.float32)
    tile[0, 0] = spike
    original = tile.copy()
    packed = encode_tile(tile, n, pin_pass=8)
    assert np.array_equal(tile, original, equal_nan=True)
    tile[0, 0] = 0.0 if np.isnan(spike) else np.copysign(11.0, spike)
    assert np.array_equal(packed, encode_tile(tile, n, pin_pass=8))
    decoded = decode_tile(packed, n, as_float=True)
    mse = np.mean((tile.ravel()[1:] - decoded.ravel()[1:]) ** 2)
    assert mse < (0.45 if n == 16 else 0.24 if n == 24 else 0.05)


def test_v3_rows_and_folded_int8() -> None:
    assert lookup_table(V3).rate_ns() == tuple(range(32, 82, 2))
    scales = (0x507E, 0x507E, 0x5085, 0x5086, 0x5081, 0x506E, 0x507B, 0x507B, 0x5058)
    codes = np.arange(1 << 18, dtype=np.uint32)
    checked = set()
    for n in lookup_table(V3).rate_ns():
        row = pair1_row(n, table=V3)
        assert (row == pair1_row(n)) == (n > 48)
        scale = int8_weight_scale("pair1", n, table=V3)
        if n > 48:
            assert scale == int8_weight_scale("pair1", n, table=V2)
            continue
        bits = scales[(n - 32) // 2]
        assert scale.inv_sw_h_bits == bits
        if row in checked:
            continue
        checked.add(row)
        weights = decode_pair1_vec(codes, row)
        folded = decode_pair1_vec(codes, row, folded=True)
        # The first three rates fall one FP16 step short of the mask ceiling.
        ceiling = np.float16(pair1_mask_ceiling(row))
        peak = np.nextafter(ceiling, np.float16(0)) if n <= 36 else ceiling
        assert max(np.abs(w.view(np.float16)).max() for w in weights) == peak
        for f, w in zip(folded, weights, strict=True):
            q, biased = folded_fma_i8(f, bits)
            assert np.array_equal(q, unfolded_fma_i8(w, bits)[0])
            assert int(biased.min()) >= 0x3581 and int(biased.max()) <= 0x367F


@pytest.mark.parametrize("n", [*range(32, 50, 2), 50, 80])
def test_v3_w18_search_and_decode(n: int) -> None:
    rate = Rate(n)
    x = np.random.default_rng(n).standard_normal(256).astype(np.float32)
    cws = pair_viterbi_tile(x, rate, table=V3, pin_pass=8)
    states, ks = expand_scalar(rate, cws)
    packed = pack_states(rate, ks, states)
    assert np.array_equal(unpack_pair1_w18(packed, rate), cws)
    expected = np.column_stack(decode_pair1_vec(cws, pair1_row(n, table=V3))).ravel()
    bits = decode_tile(packed, n, table=V3)
    assert np.array_equal(bits.ravel()[list(TENSOR_CORE_PERM)], expected)
    assert np.mean((x - expected.view(np.float16)) ** 2) < 0.11
    assert np.array_equal(bits, reconstruct_inner(packed[None, None], n, table=V3, window=18))
    assert np.array_equal(bits, decode_tile(packed, n)) == (n > 48)


def test_v3_bounds_low_rate_targets_without_changing_input() -> None:
    tile = np.random.default_rng(18).standard_normal((16, 16)).astype(np.float32)
    tile[0, :3] = np.nan, np.inf, -1e6
    original = tile.copy()
    clean = np.nan_to_num(tile.clip(-11, 11))
    packed = encode_tile(tile, 32, table=V3)
    np.testing.assert_array_equal(tile, original)
    assert np.array_equal(packed, encode_tile(clean, 32, table=V3, window=18))
