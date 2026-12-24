# STQ Lean 4 Formal Proofs

Standalone, repository-agnostic **Lean 4.37.0** proofs covering strictly the **STQ codec** (`PAIR1`, `SPEC1`, direct `0x3600` INT8 transcode, and `H128` Hadamard algebra).

Every file depends only on Lean 4 core + `Std` / `Std.Tactic.BVDecide` — no Lake manifest, no Mathlib, and no external packages are required.

## Verification

```bash
bash lean/verify.sh
```

Or check any file directly:

```bash
lean lean/pair1/Pair1BitExtract.lean
```

## Proof Inventory (170 Public Theorems · 0 `sorry` · 0 Custom Axioms)

| Suite | File | Theorems | Certified Properties |
|---|---|---:|---|
| `pair1/` | `Pair1BitExtract.lean` | 30 | Pack/unpack bijection over all $2^{16n}$ bitstreams (21 `W16` & 11 `W18` rates), 4-group $M=1$ split loader, cross-lane `rotate_up`, `W18` fragment load bounds |
| `pair1/` | `Pair1SWAR.lean` | 10 | Universal `int8` bounds `[0x3581, 0x367F]` across all 21 rates (`W16` & `W18`), $O(1)$ bitmask ceiling tightness, `nax_pack_i8_4` |
| `nax-i8/` | `FoldedFmaInt8.lean` | 24 | Exact IEEE-754 binary16 RNE semantics for folded `fma(w_folded, inv_sw_h, 0.375h)` vs unfolded `1536.0h`, zero clamp/wraparound |
| `nax-i8/` | `NaxInt32Bounds.lean` | 11 | Zero `int32` accumulator overflow for `GS=128` and full-row limits (`[-127, 127]` weights × `[-127, 127]` activations) |
| `spec1/` | `Hadamard.lean` | 42 | Sylvester $H_{2^k}$ orthogonality, involution, bilinear reconstruction identity, and `tensorCorePerm` bijection |
| `spec1/` | `HashMaskTable.lean` | 20 | `spec1-w15` 57-row odd-multiplier injectivity, zero NaN/Inf, exact `× 2^12` folding, rate bitset guards |
| `spec1/` | `TrellisBits.lean` | 33 | 57-rate (`n = 16..128`) tail-biting bit extraction, shift-bound safety, and `pair_major` bijection |
