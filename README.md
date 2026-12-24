# STQ Codec (`PAIR1` / `SPEC1`)

Reference Python codec, standalone Lean 4 formal proofs, technical write-up, and arXiv paper for **STQ (Sushi Trellis Quant)** — a 2-D codeword trellis weight format designed to eliminate the ALU bottleneck of scalar trellis decoders (`EXL3` `MCG` / `MUL1`), enable direct zero-clamp **INT8 matrix transcoding** without a BF16 round-trip, and support fractional bitrates on a **1/16 bpw** grid (`K = n/16`) per tensor or per MoE expert.

STQ is adopted across **Basalt** (NVIDIA CUDA) and **Sushi** (Apple Silicon Metal 4), with **3.05M+ combined Hugging Face downloads** across 88 repositories as of December 24, 2026.

## Repository Contents

- [`stq_codec/`](stq_codec/) — Pure Python + NumPy reference implementation (zero MLX/PyTorch/engine dependencies):
  - [`tables.py`](stq_codec/tables.py): All 3 immutable SHA-256 digest-pinned STQ K-tables (`pair1-w16-v1` `c089b4eb`, `spec1-w16` `a8acacfc`, `spec1-w15` `37f72431`).
  - [`decode.py`](stq_codec/decode.py): `PAIR1` (`W16`, `W18`, `"16+18"`), `SPEC1`, EXL3 (`MCG`, `MUL1`) reference baselines, `unpack_tile`, `pair_major` conversion, and `reconstruct_public`.
  - [`int8.py`](stq_codec/int8.py): Direct algebraic INT8 transcode (`0.375h = 0x3600` folded binary16 FMA + `pack_i8_4`, $O(1)$ bitmask ceilings, 6 FP16 constants covering all 21 rates).
  - [`hadamard.py`](stq_codec/hadamard.py): Normalized 128-point Sylvester Hadamard (`H128`) pre/post transforms.
  - [`encode.py`](stq_codec/encode.py): Reference 2-pass tail-biting 2-D `PAIR1` Viterbi tile encoder (`W16`, `W18`, `"16+18"`) + `pack_states`.
- [`tests/`](tests/) — Self-contained `pytest` suite covering table digests, pack/unpack bijection across all 57 rates, exhaustive INT8 zero-wraparound across all 65,536 `W16` codewords per rate, rational binary16 FMA parity, and Viterbi round-trips.
- [`lean/`](lean/) — **7 standalone, repo-agnostic Lean 4.37.0 codec proof modules** (**170 public theorems**, 0 `sorry`, 0 custom axioms, Lean core + `Std`/`bv_decide` only). See [`lean/README.md`](lean/README.md).
- [`blog/`](blog/) — Technical engineering write-up ([`blog/stq-pair1.md`](blog/stq-pair1.md)) with 6 Retina architecture and benchmark diagrams ([`blog/assets/`](blog/assets/)).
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

## Verify Lean 4 Proofs

Requires Lean 4.37.0 (`elan`). No Mathlib or Lake setup needed:

```bash
bash lean/verify.sh
```

## License

Licensed under the **MIT + No Claude License (`MITNC-1.0`)**. See [`LICENSE`](LICENSE).
