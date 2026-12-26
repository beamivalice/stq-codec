"""Immutable SHA-256 digest-pinned STQ K-tables (PAIR1, SPEC1)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass

HASH_MASK_SCALE: int = 4096
MCG_MULT: int = 0xCBAC1FED
MUL1_MULT: int = 0x83DCD12D


@dataclass(frozen=True, slots=True)
class HashMaskRow:
    """Single-weight hash-mask codebook row (SPEC1)."""

    mult: int
    mask: int
    scale: int = HASH_MASK_SCALE


@dataclass(frozen=True, slots=True)
class Pair1Row:
    """2-D codeword PAIR1 row for one even tile halfword count n."""

    mult: int
    rot: int
    mask0: int
    mask1: int
    scale: int = HASH_MASK_SCALE

    def fields_tuple(self) -> tuple[int, int, int, int]:
        return (self.mult, self.rot, self.mask0, self.mask1)


# Immutable pair1-w16-v1 rows for even n = 24, 26, ..., 64 (K = 1.500..4.000 bpw).
# Digest: c089b4eb
PAIR1_V1_ROWS: tuple[Pair1Row, ...] = (
    Pair1Row(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # n=24 (1.500 bpw)
    Pair1Row(0x58F41BF3, 3, 0x8ED78C13, 0x8EEE8C03),  # n=26 (1.625 bpw)
    Pair1Row(0x7AA2BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # n=28 (1.750 bpw)
    Pair1Row(0x7B229E11, 3, 0x8ED78C13, 0x8ECE8C03),  # n=30 (1.875 bpw)
    Pair1Row(0x3B22BE15, 3, 0x8ED78C13, 0x8ECE8C03),  # n=32 (2.000 bpw)
    Pair1Row(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=34 (2.125 bpw)
    Pair1Row(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=36 (2.250 bpw)
    Pair1Row(0x46C63E17, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=38 (2.375 bpw)
    Pair1Row(0x46C63E17, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=40 (2.500 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=42 (2.625 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=44 (2.750 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=46 (2.875 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=48 (3.000 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=50 (3.125 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=52 (3.250 bpw)
    Pair1Row(0xF75D60FF, 19, 0x8E6E8F9A, 0x8E258FFE),  # n=54 (3.375 bpw)
    Pair1Row(0x82439F67, 19, 0x8E6E8F9A, 0x8E258FAE),  # n=56 (3.500 bpw)
    Pair1Row(0xE2C7FC0D, 19, 0x8F408FB0, 0x8F918F89),  # n=58 (3.625 bpw)
    Pair1Row(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=60 (3.750 bpw)
    Pair1Row(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=62 (3.875 bpw)
    Pair1Row(0xE2C7FC0D, 19, 0x8F408FA0, 0x8F118FC9),  # n=64 (4.000 bpw)
)

# pair1-v2 uses W16 below n=48 and W18 from n=48 in mixed-window mode.
# The middle rates retain the exact v1 rows, including the W18 overlap at n=44,46.
PAIR1_ROWS: tuple[Pair1Row, ...] = (
    Pair1Row(0x58F61A13, 3, 0x8E358B23, 0x8EFA8913),  # n=16
    Pair1Row(0x58F61BF3, 3, 0x8E318A23, 0x8EFE8803),  # n=18
    Pair1Row(0x58F61BF3, 3, 0x8E318A23, 0x8EFE8803),  # n=20
    Pair1Row(0x58F41C0B, 3, 0x8E6D8AA8, 0x8EFA8917),  # n=22
    Pair1Row(0xD9141C2B, 3, 0x8E1E8C11, 0x8F508999),  # n=24
    *PAIR1_V1_ROWS[1:12],  # n=26..46
    Pair1Row(0xCA214107, 19, 0x8F908ECE, 0x8E2F8FFE),  # n=48
    Pair1Row(0xA28A40F1, 19, 0x8F408FA0, 0x8F118FC9),  # n=50
    Pair1Row(0xA28A40F1, 19, 0x8F408FA0, 0x8F118FC9),  # n=52
    Pair1Row(0xA28A40F1, 19, 0x8F408FA0, 0x8F118FC9),  # n=54
    Pair1Row(0xE6CE3F17, 19, 0x8F6E8F58, 0x8EAF8FBC),  # n=56
    Pair1Row(0x866395E5, 19, 0x8F538FA0, 0x8F068FC9),  # n=58
    Pair1Row(0xEA457C6D, 19, 0x8F408FA0, 0x8F118FC9),  # n=60
    Pair1Row(0x9BDE15B9, 19, 0x8F408FA8, 0x8F118FC1),  # n=62
    Pair1Row(0x9BDE15B9, 19, 0x8F408FA8, 0x8F118FC1),  # n=64
    Pair1Row(0x9BDE15B9, 19, 0x8F508FAA, 0x8F018FC3),  # n=66
    Pair1Row(0x9BDE15B9, 19, 0x8F408FA8, 0x8F118FC1),  # n=68
    Pair1Row(0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89),  # n=70
    Pair1Row(0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89),  # n=72
    Pair1Row(0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89),  # n=74
    Pair1Row(0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89),  # n=76
    Pair1Row(0xE4C7CE0D, 19, 0x8F408FB2, 0x8F918F89),  # n=78
    Pair1Row(0xE2C7CE0D, 19, 0x8F428FB0, 0x8F118FE1),  # n=80
)

# The same rate can have different constants in W16, W18 v2 and W18 v3.
PAIR1_W18_V3_ROWS: tuple[Pair1Row, ...] = (
    Pair1Row(0x46E6161F, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=32
    Pair1Row(0x46E6161F, 19, 0x8F9A8E6E, 0x8E258FFE),  # n=34
    Pair1Row(0x88204307, 19, 0x8FB58E56, 0x8E0A8FFE),  # n=36
    Pair1Row(0x88204307, 19, 0x8FB48E56, 0x8E0B8FFE),  # n=38
    Pair1Row(0x8A794117, 19, 0x8FB48E4E, 0x8E1B8FFE),  # n=40
    Pair1Row(0xCA214107, 19, 0x8F908EC6, 0x8E228FFE),  # n=42
    Pair1Row(0xCA214107, 19, 0x8F928E8E, 0x8E2D8FFE),  # n=44
    Pair1Row(0xCA214107, 19, 0x8F928E8E, 0x8E2D8FFE),  # n=46
    Pair1Row(0xCA214107, 19, 0x8FD48ECA, 0x8E6F8FFA),  # n=48
    *PAIR1_ROWS[17:],  # n=50..80
)

# Immutable spec1-w15 rows for even n = 16, 18, ..., 128 (K = 1.000..8.000 bpw).
# Digest: 37f72431
SPEC1_W15_ROWS: tuple[HashMaskRow, ...] = tuple(
    HashMaskRow(m, k)
    for m, k in (
        (0x84D1CF89, 0x8FE08947),
        (0x84C1CF49, 0x8FE48A47),
        (0x84D1CFE9, 0x8FE08A47),
        (0x84D1CFC9, 0x8FF08B67),
        (0x84C1CF49, 0x8FE08B47),
        (0x84C1CF99, 0x8FA08B66),
        (0x862C1D37, 0x8FF28C50),
        (0x84641FB7, 0x8FA08C40),
        (0x846C1FA7, 0x8FE08C80),
        (0x844C1FD7, 0x8FFE8C98),
        (0x846C1FA7, 0x8FFE8D10),
        (0x845C1F77, 0x8FFA8E10),
        (0x843C1FA7, 0x8FFE8E40),
        (0x843C1FA7, 0x8FFE8E40),
        (0x842C1FC7, 0x8FFF8F00),
        (0x843C1FB7, 0x8FFE8F10),
        (0x84181FB5, 0x8FE08F80),
        (0x84081F75, 0x8FFA8F72),
        (0x84081F75, 0x8FD68FD0),
        (0x84241F27, 0x8FFC8FC0),
        (0x84081F73, 0x8FE08F80),
        (0x84081F75, 0x8FBE8FF0),
        (0x3FED4CEF, 0x8FE08FE0),
        (0x3FED4CEF, 0x8FC18FF2),
        (0x3FED4CEF, 0x8FF08FF0),
        (0x3FED4CEF, 0x8FE28FF0),
        (0x3FED4CEF, 0x8FE08FE0),
        (0x80081B7B, 0x8FF08FC8),
        (0x80081B7B, 0x8FF48FC0),
        (0x400036CB, 0x8F448FFF),
        (0x400036CB, 0x8FE48FFF),
        (0x400036CB, 0x8F448FF9),
        (0x8000387B, 0x8FE08FF7),
        (0x8000387B, 0x8FC08FEE),
        (0x80003779, 0x8FE88FFE),
        (0x80003779, 0x8FC88FFC),
        (0x80003779, 0x8FCA8FFC),
        (0x80003779, 0x8FCC8FFE),
        (0x80003879, 0x8FFC8FEF),
        (0x50003851, 0x8FF98FFF),
        (0xD0003751, 0x8FF98FFF),
        (0x50003851, 0x8FF98FF6),
        (0xD0003931, 0x8FF98FFF),
        (0xD0003931, 0x8FF98FFA),
        (0xD0003931, 0x8FF48FFA),
        (0x300031B1, 0x8FFB8FFC),
        (0x300031B1, 0x8FFA8FFE),
        (0x300031B1, 0x8FFB8FFC),
        (0xC00031F1, 0x8FFE8FFA),
        (0x400031F1, 0x8FFE8FFE),
        (0x400031F1, 0x8FFE8FFE),
        (0x40003931, 0x8FFC8FFC),
        (0x40003931, 0x8FFC8FFC),
        (0x40003931, 0x8FF88FFE),
        (0x40003931, 0x8FF88FFC),
        (0x80003811, 0x8FFC8FFC),
        (0x80003811, 0x8FFC8FFC),
    )
)

# Immutable spec1-w16 rows for even n = 16, 18, ..., 128 (K = 1.000..8.000 bpw).
# Digest: a8acacfc
SPEC1_W16_ROWS: tuple[HashMaskRow, ...] = tuple(
    HashMaskRow(m, k)
    for m, k in (
        (0x84851707, 0x8FFE8AD0),
        (0x7B7F1635, 0x8FFE8BD0),
        (0x79A0E3C5, 0x8FFE8AC0),
        (0x899D2319, 0x8FFE8BD8),
        (0x862D1C19, 0x8FEE8C30),
        (0x862D1D37, 0x8FEE8C30),
        (0x862D1D37, 0x8FFE8C10),
        (0x842F1F37, 0x8FFC8D10),
        (0x840F1F67, 0x8FFC8D10),
        (0x844F1F77, 0x8FFE8D40),
        (0x840D1F37, 0x8FFE8E10),
        (0x84091F33, 0x8FE88E00),
        (0x844D1F77, 0x8FE08E00),
        (0x843C1FA7, 0x8FFE8E40),
        (0x844C1F7F, 0x8FFC8F02),
        (0x841C1FB9, 0x8FE88F04),
        (0x842C1FC7, 0x8FFE8FD0),
        (0x83FC1FA3, 0x8FFE8FD0),
        (0x83FC1FA3, 0x8FFE8FC1),
        (0x83FC1FA3, 0x8FFE8FD0),
        (0x83FC1FA3, 0x8FEE8FC0),
        (0x84061F77, 0x8FD08F80),
        (0x84081F6F, 0x8FFE8FC0),
        (0x84081F25, 0x8FFE8FE0),
        (0x83F81F6F, 0x8FF48FC0),
        (0x83F81F6F, 0x8FF68FE0),
        (0x83F81F6F, 0x8FEE8FE0),
        (0x7E2BEFF9, 0x8FE18FE6),
        (0x84081F91, 0x8FFE8FD4),
        (0x80081E93, 0x8FEA8FF0),
        (0x84081FB7, 0x8FF28FFD),
        (0x84069F27, 0x8FE48FD0),
        (0x80040719, 0x8FF08FF8),
        (0xD0001BCF, 0x8FFA8FFC),
        (0xD0001BCF, 0x8FF68FFC),
        (0xB0001BEF, 0x8FDE8FF6),
        (0x80001B61, 0x8FFE8FFD),
        (0x80001B9F, 0x8FFE8FF0),
        (0x80001BCF, 0x8FDE8FFC),
        (0x8000189F, 0x8FEE8FE0),
        (0xC0001B27, 0x8FF88FF4),
        (0xD0001A91, 0x8FFE8FF0),
        (0xB0001BEF, 0x8FFE8FE4),
        (0xD0001871, 0x8FDC8FF8),
        (0xD0001871, 0x8FFE8FF8),
        (0xD0001871, 0x8FFC8FFF),
        (0xD0001871, 0x8FFC8FFF),
        (0xB00018EF, 0x8FF48FFC),
        (0x30001867, 0x8FFE8FFE),
        (0xB00018EF, 0x8FFA8FF8),
        (0xB00018EF, 0x8FFE8FF8),
        (0xB00018EF, 0x8FFE8FF9),
        (0xB00018EF, 0x8FFC8FF8),
        (0xB00018EF, 0x8FFE8FF8),
        (0x40001809, 0x8FFE8FFC),
        (0xB00018BF, 0x8FFE8FFC),
        (0x80001871, 0x8FFC8FFA),
    )
)

def digest_of(ns: Sequence[int], rows: Sequence[Sequence[int]]) -> str:
    """First 8 lowercase hex digits of SHA-256 over canonical STQ table lines.

    Each row is formatted as ``<n decimal>,<f0:08x>,...\n`` in ascending ``n`` order.
    """
    h = hashlib.sha256()
    for n, row in zip(ns, rows, strict=True):
        fields = ",".join(f"{v & 0xFFFFFFFF:08x}" for v in row)
        h.update(f"{n},{fields}\n".encode("ascii"))
    return h.hexdigest()[:8]


@dataclass(frozen=True, slots=True)
class CodebookTable:
    name: str
    codebook: str
    default_window: int | str
    digest: str
    n_lo: int
    rows: tuple[Pair1Row | HashMaskRow, ...]

    def rate_ns(self) -> tuple[int, ...]:
        return tuple(self.n_lo + 2 * i for i in range(len(self.rows)))

    def row_for_n(self, n: int) -> Pair1Row | HashMaskRow | None:
        if n % 2 != 0 or n < self.n_lo:
            return None
        idx = (n - self.n_lo) // 2
        if idx >= len(self.rows):
            return None
        return self.rows[idx]

    def compute_digest(self) -> str:
        raw_rows = [
            r.fields_tuple() if isinstance(r, Pair1Row) else (r.mult, r.mask)
            for r in self.rows
        ]
        return digest_of(self.rate_ns(), raw_rows)


TABLES: dict[str, CodebookTable] = {
    "pair1-w16-v1": CodebookTable(
        name="pair1-w16-v1",
        codebook="pair1",
        default_window=16,
        digest="c089b4eb",
        n_lo=24,
        rows=PAIR1_V1_ROWS,
    ),
    "pair1-v2": CodebookTable(
        name="pair1-v2",
        codebook="pair1",
        default_window="16+18",
        digest="8ce0c41f",
        n_lo=16,
        rows=PAIR1_ROWS,
    ),
    "pair1-w18-v3": CodebookTable(
        name="pair1-w18-v3",
        codebook="pair1",
        default_window=18,
        digest="9ed5fd49",
        n_lo=32,
        rows=PAIR1_W18_V3_ROWS,
    ),
    "spec1-w15": CodebookTable(
        name="spec1-w15",
        codebook="spec1",
        default_window=15,
        digest="37f72431",
        n_lo=16,
        rows=SPEC1_W15_ROWS,
    ),
    "spec1-w16": CodebookTable(
        name="spec1-w16",
        codebook="spec1",
        default_window=16,
        digest="a8acacfc",
        n_lo=16,
        rows=SPEC1_W16_ROWS,
    ),
}


def lookup_table(name: str) -> CodebookTable:
    if name not in TABLES:
        raise KeyError(f"unknown STQ codebook table: {name!r}")
    return TABLES[name]


def pair1_row(n: int, *, table: str | None = None) -> Pair1Row:
    """Return the PAIR1 row for n, using the current mixed-window table by default."""
    tbl = lookup_table("pair1-v2" if table is None else table)
    row = tbl.row_for_n(n)
    if tbl.codebook != "pair1" or row is None:
        raise ValueError(f"table {tbl.name!r} has no PAIR1 row for n={n}")
    assert isinstance(row, Pair1Row)
    return row
