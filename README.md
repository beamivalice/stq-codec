# STQ Codec (`PAIR1` / `SPEC1`)

Reference Python codec, standalone Lean 4 formal proofs, technical write-up, and tex paper for **STQ (Sushi Trellis Quant)** — a 2-D codeword trellis weight format designed to eliminate the ALU bottleneck of scalar trellis decoders (`EXL3` `MCG` / `MUL1`), enable direct zero-clamp **INT8 matrix transcoding** without a BF16 round-trip, and support fractional bitrates on a **1/8 bpw** grid (`K = n/16`) per tensor or per MoE expert.

STQ is adopted across **Basalt** (NVIDIA CUDA) and **Sushi** (Apple Silicon Metal 4), with **3.05M+ combined Hugging Face downloads** across 88 repositories as of December 24, 2026.

## Repository Contents

- [`stq_codec/`](stq_codec/) — Pure Python + NumPy reference implementation (zero MLX/PyTorch/engine dependencies):
  - [`tables.py`](stq_codec/tables.py) holds the versioned PAIR1 and SPEC1 tables and their SHA-256 digests.
  - [`decode.py`](stq_codec/decode.py): `PAIR1` (`W16`, `W18`, `"16+18"`), `SPEC1`, EXL3 (`MCG`, `MUL1`) reference baselines, `unpack_tile`, `pair_major` conversion, and `reconstruct_public`.
  - [`int8.py`](stq_codec/int8.py): Direct algebraic INT8 transcode (`0.375h = 0x3600` folded binary16 FMA + `pack_i8_4`, $O(1)$ bitmask ceilings).
  - [`hadamard.py`](stq_codec/hadamard.py): Normalized 128-point Sylvester Hadamard (`H128`) pre/post transforms.
  - [`encode.py`](stq_codec/encode.py): Reference 2-pass tail-biting 2-D `PAIR1` Viterbi tile encoder (`W16`, `W18`, `"16+18"`) + `pack_states`.
- [`tests/`](tests/) — Self-contained `pytest` suite covering table digests, pack/unpack bijection across all 57 rates, exhaustive INT8 checks for PAIR1 W16 and W18, rational binary16 FMA parity, and Viterbi round-trips.
- [`lean/`](lean/) — **7 standalone, repo-agnostic Lean 4.37.0 codec proof modules** (**170 public theorems**, 0 `sorry`, 0 custom axioms, Lean core + `Std`/`bv_decide` only). See [`lean/README.md`](lean/README.md).
- [`blog/`](blog/) — [How I built PAIR1](blog/stq-pair1.md), with [diagrams and benchmark data](blog/assets/).
- [`paper/`](paper/) — Formal arXiv LaTeX preprint ([`paper/stq_pair1.tex`](paper/stq_pair1.tex), [`paper/references.bib`](paper/references.bib)).

## Quick Start

```bash
pip install -e ".[dev]"
pytest -v
```

```python
import numpy as np
from stq_codec import Codebook, Window, decode_tile, encode_tile, folded_fma_i8, int8_weight_scale

rng = np.random.default_rng(0)
tile = rng.standard_normal((16, 16)).astype(np.float32)

# Encode and decode a 16x16 tile at K = 2.0 bpw (n = 32 uint16 halfwords)
packed = encode_tile(tile, rate=32, window=Window.W16)
weights_f16 = decode_tile(packed, rate=32, codebook=Codebook.PAIR1, as_float=True)

# Direct zero-clamp INT8 transcode via folded 0.375h binary16 FMA
w_folded = decode_tile(packed, rate=32, codebook=Codebook.PAIR1, folded=True)
scale = int8_weight_scale(Codebook.PAIR1, rate=32, window=Window.W16)
q_i8, biased_u16 = folded_fma_i8(w_folded, scale.inv_sw_h_bits)
assert int(biased_u16.min()) >= 0x3581 and int(biased_u16.max()) <= 0x367F
```

## Choosing a PAIR1 table

Python and `bento quant` still default to `pair1-v2`. Choose `pair1-w18-v3` for W18 from K2. It has nine new rows through K3 and keeps the v2 rows above K3.

Compare [decode speed](blog/stq-pair1.md#decode-speed), [quality](blog/stq-pair1.md#quality) and [encode cost](blog/stq-pair1.md#encode-cost) on the same K1 to K5 grid.

| Table | Digest | W16 | W18 |
|---|---|---|---|
| `pair1-w16-v1` | `c089b4eb` | K1.5 to K4 | K2.75 to K4 |
| `pair1-v2` | `8ce0c41f` | K1 to K2.875 | K2.75 to K5 |
| `pair1-w18-v3` | `9ed5fd49` | Unsupported | K2 to K5 |

Rates step by 0.125 bits per weight. The default switches to W18 at K3. Asking for W16 at K3 through K4 without naming a table selects the original W16 rows. With v3, omit the window or pass `window=18`.

```python
import numpy as np
from stq_codec import Rate, decode_tile, encode_tile, int8_weight_scale

tile = np.random.default_rng(0).standard_normal((16, 16)).astype(np.float32)
rate = Rate.from_k(2.5)
table = "pair1-w18-v3"
packed = encode_tile(tile, rate, table=table)
weights = decode_tile(packed, rate, table=table, as_float=True)
scale = int8_weight_scale("pair1", rate, table=table)
```

In [Bento and Sushi](https://github.com/beamivalice/sushi/pull/1570), use `--codebook pair1 --codebook-table pair1-w18-v3 --k 2.5` for a tensor or `--expert-codebook pair1 --expert-codebook-table pair1-w18-v3 --experts-k 2.5` for routed experts.

On v3 and the newly searched v2 rows, both encoders limit each search target to ±11 and treat NaN as zero. This keeps one outlier from saturating the FP16 path costs for an entire tile. The input array stays untouched.

**Reading existing data**

Keep the table and window with raw tiles. At K3, v2 and v3 both use W18 but decode the same bytes to different weights. For older tiles pass `table="pair1-w16-v1"` and the original window. When reading a Bento file, use each tensor's `table`, `window` and `n` from `stq_tensors`. The same arguments work with `reconstruct_inner` and `reconstruct_public`. The latter follows the FP32 accumulation order in `bento dequant` so the final FP16 rounding agrees.

## Verify Lean 4 Proofs

Requires Lean 4.37.0 (`elan`). No Mathlib or Lake setup needed:

```bash
bash lean/verify.sh
```

## License

Licensed under the **MIT + No Claude License (`MITNC-1.0`)**. See [`LICENSE`](LICENSE).
