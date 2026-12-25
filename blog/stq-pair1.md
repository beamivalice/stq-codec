# Escaping the ALU Wall: STQ Codec

*2026-12-24 · Sushi `v2.0` · Theinruj Toranavikrai (`@beamster`)*

[Back to the README](../README.md) · [STQ Quantization Guide](../docs/usage-stq.md) · [Pack Format Contract](../docs/pack-format.md) · [Trellis Engine Internals](../docs/engine-trellis-experts.md)

---

If you have ever tried to run a huge language model on your own machine, you know the usual trade-off: make the files small enough to fit in memory, and the model starts losing its mind; keep it smart, and it barely fits or crawls along. When I finally got a high-quality compressed format running on my Mac, something felt off. The files were half the size of a normal 4-bit model, so reading them from memory should have made everything noticeably faster—yet the chip felt strangely sluggish. It turned out the GPU wasn't waiting on memory at all; it was burning time solving little math puzzles just to figure out what each compressed number was. This is the story of how I ran into that wall, took the format apart to see why it happened, and built a simpler one that is now running on both Macs and NVIDIA GPUs with over three million downloads.

When I started building Sushi to serve large MoE models locally on Apple Silicon, EXL3 looked like the right weight format. Scalar affine quants (4-bit RTN, K-quants, MXFP4) are cheap to unpack, but below ~3.5 bits per weight their quality drops off fast. On a controlled MiniCPM5-1B test, uncalibrated 4-bit affine quantization has 5.2× to 6.5× higher KLD against the teacher than a 4-bit trellis quantizer. QTIP and EXL3 fixed the quality side with 128-point Hadamard rotations, LDLQ error feedback, and a 16-bit sliding-window Viterbi trellis.

Then I profiled EXL3 on an Apple M5 Max and an M1 Max. The kernels were not memory-bandwidth-bound. They were ALU-bound.

Single-token decode (`M = 1`) is supposed to scale with bytes read from DRAM. On a 600–800 GB/s Mac, cutting weights from 4 bpw down to 2 bpw should make generation noticeably faster. With EXL3's `MUL1` and `MCG` codebooks, that wasn't happening:

- `MUL1` multiplies each 16-bit codeword by `0x83DCD12D`, unpacks and sums all four bytes, builds an FP16 value at `0x6400 + byte_sum`, and runs an FP16 FMA to normalize it. That comes out to ~20 ALU ops for every pair of weights (`2 imul, 6 and, 4 shr, 6 add, 2 fma`).
- `MCG` is cleaner: `(0x3B603B60 ^ ((cw * 0xCBAC1FED) & 0x8FFF8FFF))`, reinterpret as `half2`, add the two halves. Even then, every weight pair costs 8 core ops (`2 imul, 2 and, 2 xor, 2 hadd`, plus `+2 and` when the window is narrower than 16 bits) and two separate bitstream extractions.

On M5, integer decode ALU and DRAM reads do not hide each other at low bitrates. And during prefill or speculative verification, decoding trellis weights back to FP16 or BF16 leaves half of the GPU's matrix compute sitting idle, because INT8×INT8 matrix units (Apple M5 NAX and NVIDIA Tensor Cores) run at 2× the MAC rate of FP16/BF16.

I wanted a format that kept EXL3's rate-distortion quality, cut decode ALU enough to get back to memory bandwidth, had a direct path into INT8 matrix units without touching BF16, and supported per-rate constant tables with fine fractional bitrates per expert or per tensor. That work became **STQ (Sushi Trellis Quant)** and its two-dimensional codec **`PAIR1`**.

![STQ PAIR1 2-D Codeword Decode Architecture](assets/stq-pair1-decode-pipeline.png)

---

## 1. Dropping the XOR and Folding $2^{12}$ (`SPEC1`)

The first thing I cut was `MCG`'s `XOR 0x3B603B60`.

`MCG` uses that `XOR` to push the two masked FP16 halves into exponent binades near `±1.0`. If you remove the `XOR` and pick a mask like `0x8FFE8FD0` that zeroes exponent bits 12..14 of both halves, every half stays in biased FP16 exponent `0..3`:

```metal
const uint p = cw * mult;
const half2 h = as_type<half2>(p & mask);   // exp <= 3, zero NaN or Inf possible
const half w_unscaled = h.x + h.y;          // scaled down by exactly 2^-12
```

Because `exp <= 3`, no codeword out of $2^{16}$ can ever produce a NaN or Inf. The two halves are tiny (often subnormal), bounded by $|h_x + h_y| < 2^{-10}$. Multiplying by $4096 = 2^{12}$ shifts every single value—subnormals included—losslessly into normal FP16 binades (`|w| < 4.0`, `RMS ≈ 1.24`) with zero rounding error.

More importantly, `4096` is an exact power of two. In GEMV, we accumulate in FP32, so `* 4096.0f` factors straight out of the inner dot-product loop (`TRELLIS_FOLD4096`). We never multiply weights by 4096 inside the loop; we multiply the final FP32 sum once per output channel before converting back to F16. (Folding it into `svh` does not work, because inner sums are stored in F16 before `svh` runs and small activations would underflow.)

Pairing that XOR-free decode with a per-rate searched `(mult, mask)` table gives **STQ `SPEC1`**. It saves two `xor` ops per pair over `MCG` and beats `MCG` in reconstruction MSRE at every single rate from `K = 1.0` to `K = 8.0` (−0.7% to −10.9%). We still use `SPEC1` for dense trunks, embeddings, and `lm_head` at K4–K8.

---

## 2. Two-Dimensional Codewords (`PAIR1`)

Unpacking weights one at a time is a bit like opening a brand-new shipping box for every single bolt. Even after trimming away the extra step, we were still reaching into the packed file, doing a full scramble of bits, and pulling out just one number—leaving most of the freshly scrambled randomness unused on the floor. The turning point came from a simple question: if one scramble already has more than enough information for two numbers, why not pull out a pair at once and skip every other lookup?

Even after dropping the `XOR`, a scalar trellis still does one bitstream extraction and one 32-bit multiply per weight. Look at the 32-bit product `p = cw * mult`, though: it already has 32 mixed bits, which is more entropy than one low-bit weight uses.

`PAIR1` uses that one product to decode **two** adjacent weights $(w_{2j}, w_{2j+1})$ on the exact same circular bitstream:

- Skip every even-indexed window `win(2j)`.
- Read only the $W$-bit window ending at the odd weight `win(2j+1)`.
- Run one 32-bit multiply `p = cw * mult`.
- Mask `p` directly for $w_{2j}$, rotate `p` left by `rot` bits (`3` or `19`, per rate), and mask the rotated word for $w_{2j+1}$.

This is the entire decode helper:

```metal
template<uint N> static inline half2 trellis_unscaled_n(uint2 cw) {
  constexpr trellis_pair_row r = trellis_pair_row_at(N);
  const uint c = cw.y & TRELLIS_WIN_MASK_N(N);
  const uint p = c * r.mult;
  const uint p_rot = uint(as_type<ulong>(uint2(p, p)) >> (32u - r.rot));
  const half4 h = as_type<half4>(uint2(p & r.mask0, p_rot & r.mask1));
  return h.xz + h.yw;
}
```

A few details make this work well in practice:

1. **Half the extractions and half the multiplies.** Even codewords (`cw.x`) are never unpacked at all. Because `r.mult` is odd, `c * r.mult mod 2^32` is bijective and mixes bits across all 32 positions. Rotating `p` by `3` or `19` puts different bit slices under the sign, exponent, and mantissa fields of `mask1` versus `mask0`, so `(w0, w1)` behaves like a 2-D Gaussian codebook of $2^W$ points from one `imul`.
2. **64-bit funnel shift instead of `rotate()`.** Replacing `metal::rotate(p, r.rot)` with `uint(as_type<ulong>(uint2(p, p)) >> (32u - r.rot))` (contributed by `@odokododok`) lowers to a hardware extract on Apple Silicon and gave `+3.2%` prefill on M5 DeepSeek-V4.1 and `+1.2%` decode on M1 Qwen3.8-Flash-Next, bit-exact.
3. **Half as many Viterbi steps.** On the encoder side (see `stq_codec/encode.py`), the trellis steps once per weight pair (128 steps per `16×16` tile instead of 256), taking $k_j = \lfloor (j+1)n / 8 \rfloor - \lfloor jn / 8 \rfloor \approx 2K$ fresh bits per step and scoring $(x_{2j} - w_0)^2 + (x_{2j+1} - w_1)^2$ across $2^W$ edges. Afterward, `expand_scalar` writes those fresh bits back into the normal circular tile bitstream.

There is one real trade-off with 2-D steps: because each pair consumes $2K$ fresh bits, the trellis carries $W - 2K$ bits of state memory instead of $W - K$.

- From `K = 1.5` to `K = 2.625`, `W = 16` still keeps 10.75 to 13 bits of state (1,024 to 8,192 states). With per-rate searched constants, `PAIR1` beats EXL3 `MCG` (w15) in MSRE on both synthetic Gaussian tiles (−0.16% to −1.07%) and real transformer weights (−0.19% to −1.13%).
- At `K = 3.0` to `4.0`, `16 - 2K` drops to 8–10 bits (256–1,024 states), and `W16` gives up +0.69% to +3.04% MSRE against `MCG`.

To close that upper-rate gap without adding a single byte on disk, we added **`PAIR1-W18`** and mixed **`16+18`** windows (`--pair1-window auto`). The window width only changes how many overlapping bits of the circular stream the decoder hashes—storage size is identical. Mixed `16+18` keeps `W16` through `K = 2.875` ($n \le 46$, avoiding a 3rd-word GEMV cliff at $n = 44$) and switches to `W18` (4× more states, 262,144 2-D codewords) at `K >= 3.0`.

![Codebook Ablation: STQ PAIR1 and SPEC1 vs EXL3 MCG](assets/stq-pair1-speed-vs-quality.png)

In the controlled October 2026 codebook-only ablation above (isolating pure decode ALU on the same pre-4-group M5 Max kernel, 16 experts, `2560×640`, top-10, 1 row):

| Codebook | Core Ops / Pair | Extractions / Pair | M5 Max GEMV (`K = 2.0 / 2.5 / 3.0 / 4.0`) | M1 Max vs `MCG` (`K = 1.5..4.0`) |
|---|---:|---:|---|---|
| EXL3 `MUL1` | ~20 | 2 | ~1.08–1.25× `MCG` | slower (no lane fast paths) |
| EXL3 `MCG` (w15) | 8 | 2 | `49.1 / 50.4 / 52.0 / 50.3 µs` | `1.000×` |
| STQ `SPEC1` | 6 (`2 imul, 2 and, 2 hadd`) | 2 | `46.3 / 47.8 / 48.2 / 47.3 µs` (−5 to −7%) | `0.942–0.978×` (med `0.957×`) |
| **STQ `PAIR1`** | **6 (`1 imul, 1 funnel, 2 and, 2 hadd`)** | **1** | **`45.2 / 45.1 / 45.8 / 45.0 µs` (−8 to −11%; −15.9% at `K=2.625`)** | **`0.851–0.914×` (med `0.886×`)** |

That table only reflects the bare codec swap before our December 2026 kernel rewrites. Current `v1.11.2`/`v2.0` kernels go much further—more on those measurements below.

---

## 3. Direct INT8 NAX Transcode (No BF16, No Clamp, No Reduction)

Reading a long prompt—say, pasting half a codebase into a chat—is a completely different problem from typing out a reply one word at a time. Your computer stops waiting on memory and starts pushing its math units as hard as they can go. Modern chips have an express lane built for small whole numbers that runs twice as fast as the regular decimal lane. The catch is that if you unpack your weights into regular decimals first and then scramble to measure, rescale, and round them into whole numbers on the fly, you spend all your savings on busywork before the express lane even starts. I wanted a straight shot from the compressed bits into that fast lane—no detour, no measuring pass, and no slow safety checks.

Prefill and multi-row speculative verify are compute-bound. Apple M5's NAX (`matmul2d` `16×32×32`) and NVIDIA Tensor Cores both run `int8 × int8 → int32` at 2× the MAC throughput of FP16/BF16.

Normally, converting decoded trellis weights to `int8` on the fly eats that 2× advantage. You would have to rescale weights to FP16/BF16, run a cross-thread max-abs reduction to find a scale, divide, clamp to `[-127, 127]`, cast to integer, and pack four bytes.

With `PAIR1`, we skip every single one of those steps.

![Direct INT8 NAX Transcode via Folded 0.375h Magic Bias](assets/stq-pair1-int8-transcode.png)

Because every `PAIR1` mask zeroes the high FP16 exponent bits, the maximum possible magnitude across all $2^{16}$ (W16) and $2^{18}$ (W18) codewords is fixed by the bitmask itself:

$$M_{\max}(n) = 4096 \cdot \max_{i \in \{0,1\}}\big(\operatorname{f16}(\text{mask}_{i,\text{lo}} \mathbin{\&} \text{0x7FFF}) + \operatorname{f16}(\text{mask}_{i,\text{hi}} \mathbin{\&} \text{0x7FFF})\big)$$

Across all 21 `PAIR1` rates, `inv_sw_h = half(127.0 / M_max)` collapses to just **6 FP16 constants** (`0x51CE`, `0x51D1`, `0x507E`, `0x5087`, `0x5034`, `0x5045`), identical between W16 and W18.

Now feed the **unscaled** `PAIR1` half-sum `w` (still at $2^{-12}$, never multiplied by `4096.0h` and never cast to BF16) into one FP16 FMA with bias **`0.375h`** (`0x3600` = $1536 \cdot 2^{-12}$):

```metal
__attribute__((always_inline)) static inline uint nax_pack_i8_4(half2 a, half2 b) {
  const uchar4 c0 = as_type<uchar4>(a);
  const uchar4 c1 = as_type<uchar4>(b);
  return as_type<uint>(uchar4(c0.x, c0.z, c1.x, c1.z));
}

template<uint N>
__attribute__((always_inline)) static inline uint2 nax_wfrag_i8_k(
    const device uint *words, uint lane, half inv_sw_h) {
  const half2 inv2 = half2(inv_sw_h);
  const nfrag w = nax_wfrag_k<N, /*Scaled=*/false>(words, lane);
  const half2 bias = half2(0.375h);   // 0x3600: exp=13 (ULP=2^-12), significand=1536
  const half2 q0 = metal::fma(half2(w[0], w[1]), inv2, bias);
  const half2 q1 = metal::fma(half2(w[2], w[3]), inv2, bias);
  const half2 q2 = metal::fma(half2(w[4], w[5]), inv2, bias);
  const half2 q3 = metal::fma(half2(w[6], w[7]), inv2, bias);
  return uint2(nax_pack_i8_4(q0, q1), nax_pack_i8_4(q2, q3));
}
```

Here is why `0x3600` works without a clamp or an `fcvt` instruction:
- `0x3600` has biased FP16 exponent 13 (so 1 ULP $= 2^{-12}$) and significand `1536 = 6 × 256` (low byte `0x00`, with a borrow bit sitting cleanly at bit 8).
- Adding any scaled unscaled weight $w \cdot \text{inv\_sw\_h} \in (-127.5 \cdot 2^{-12},\, +127.5 \cdot 2^{-12})$ rounds-to-nearest-even in hardware to `0x3600 + r` for $r \in [-127, +127]$.
- Positive `r` gives `0x3600 + r` (low byte `r`). Negative `r` borrows from bit 8 and gives `0x3500 + (256 + r)` (low byte `r mod 256`, exact two's complement).
- Every single one of the $2^{32}$ hash products across all 21 rates lands strictly inside `[0x3581, 0x367F]`. It can never hit `0x3580` or `0x3680`, so `+128 → -128` wraparound is impossible. We verified this exhaustively in Lean 4 (`Pair1SWAR.lean` and `FoldedFmaInt8.lean`).

`nax_pack_i8_4` then swizzles the low bytes of four `half`s into one packed `uint` (4 × `int8`). Four simdgroups cooperatively fill a double-buffered 8 KiB `uint4` threadgroup tile per `K = 128` Hadamard block and feed Metal 4's `matmul2d<16, 32, 32>` `int8_t × int8_t → int32_t` unit. The `int32` accumulator restarts every 128 elements (peak $|128 \times 127 \times 128| = 2{,}080{,}768 \ll 2^{31}-1$), and the single compile-time reciprocal `sw_f32 = 1.0f / float(inv_sw_h)` is multiplied once in the epilogue.

On M5 Max dense projections, this zero-copy INT8 NAX path hits **103.7 TOPS end-to-end**, beating FP16 NAX on 28/30 shapes and pre-decoded FP16 GEMM on 30/30 shapes with zero decoded weight scratch. On an 80-core M5 Ultra (`v1.11.0`), DeepSeek-V4.1-Flash-1214 2.7bpw prefill reached **4,523–5,760 tok/s** across 4k–128k context (up from 2,645–3,035 tok/s on earlier FP16 NAX).

---

## 4. The `M = 1` Decode Shortcut

Single-token generation (`M = 1`) does not fill matrix tiles, so Sushi runs a SIMD GEMV where each of the 32 lanes in a simdgroup owns 8 consecutive weights (4 `PAIR1` pairs = 4 odd codewords `c0..c3`) per `16×16` tile.

Even after cutting multiplies in half with `PAIR1`, our early `M = 1` kernels still did too much bit-unpacking work at fractional rates: 3 device word loads per lane, 64-bit `ulong` shift-ORs, and wraparound conditionals. In `v1.11.2` / `v2.0`, we replaced the generic reader with a rate-specialized **4-group `M = 1` split loader**.

![The M = 1 Decode Shortcut and Dec 2026 PAIR1 Kernel Gains](assets/stq-pair1-m1-shortcut.png)

Two properties of `PAIR1` make the shortcut possible:

1. **Shorter lane bit span (`TRELLIS_LANE_FIRST = 1`).** Because weight `0`'s window is never read, each lane's bit span starts at weight `1` instead of weight `0`, shrinking by $K$ bits. For every rate $n \le 42$ (`K <= 2.625`), all four odd codewords fit in a single 32-bit `uint` with zero 64-bit registers.
2. **Cross-lane shuffles instead of a 3rd memory load.** Whenever `c0` spills past bit 32, those upper bits are already sitting in `lane - 1` (mod 32). Pulling them with `simd_shuffle_rotate_up` costs one register instruction instead of a device load and a second funnel.

`trellis_p1_load<N>` and `trellis_p1_decode4<N>` compile-time specialize across all 21 W16 rates into four groups:

- **`G1` (`n = 32`, `K = 2.0 bpw`):** Each lane loads just **2 bytes** (`((const device ushort *)words)[lane ^ 1u]`, where `^ 1` matches little-endian halfword order inside 32-bit words). One `simd_shuffle_rotate_up(a, 1u)` pulls the preceding lane's 16 bits—wrapping `lane 31 → lane 0` automatically—and three constant-offset `extract_bits` calls produce all four codewords:
  ```metal
  const uint a = ((const device ushort *)words)[lane ^ 1u];
  const uint v = (simd_shuffle_rotate_up(a, 1u) << 16u) | a;
  return uint4(extract_bits(v, 12u, 16u), extract_bits(v, 8u, 16u),
               extract_bits(v,  4u, 16u), a);
  ```
- **`G2` (`n = 24..44, n ≠ 32`):** One unaligned 8-byte `packed_uint2` load per lane, `simd_broadcast(raw.y, 31u)` for lane-0 wraparound, one 32-bit funnel, and constant-offset `extract_bits`.
- **`G3` (`n = 46..62`):** Two scalar `uint` loads, never three; `simd_shuffle_rotate_up(w0, 1u)` supplies any bits of `c0` past bit 32.
- **`G4` (`n = 64`, `K = 4.0 bpw`):** Lane `l` owns `words[lane]` and `words[(lane + 31u) & 31u]`. Zero shuffles, zero 64-bit funnels, just byte shifts and `extract_bits`.

Around the loader, three layout choices keep the pipeline fed:
- **`pair_major` tile order (`.trellis_pm`, 16 KiB page-aligned):** Storing tiles as `[E, OT/2, IT, 2, n]` instead of `[E, IT, OT, n]` keeps an output tile pair's entire `K` reduction contiguous in DRAM.
- **4-load-first hoisting and low-register epilogues:** Issuing all four tile loads ahead of decode hides L1 latency; combining 32-column threadgroups, higher simdgroup occupancy, and a bank-conflict-free shared-memory epilogue dropped Mistral 5 `PAIR1` decode register pressure from `108` down to `57` with `0 B` stack spill.
- **Deferred `× 4096.0f`:** Applied once per output channel in FP32 (`−4–5%` wall time, bit-exact).

### Current Dec 2026 Kernel Numbers (`v1.11.1` / `v1.11.2`)

The clearest test of whether `PAIR1` actually escaped the ALU wall is comparing it head-to-head against **native 4-bit MXFP4** on the exact same models (`v1.11.1`, 80-core Apple M5 Ultra, 8k–128k context):

![STQ PAIR1 (2 to 2.4 bpw) vs Native MXFP4 (4 bpw)](assets/stq-pair1-vs-mxfp4.png)

- On **NemoChonk-Nano 95B**, **STQ `PAIR1` 2bpw** (`27.0 GiB`) is 45% smaller than **MXFP4** (`49.1 GiB`), hits **96% of MXFP4 NAX prefill speed** (`5,895 / 5,531 / 5,095 tok/s` vs `6,146 / 5,769 / 5,297` at 8k / 64k / 128k), beats MXFP4 by **+11% on Non-NAX prefill** (`2,318` vs `2,089`), and runs **faster than MXFP4 in decode from 8k to 128k** (`194.9 / 216.5 / 203.8 / 189.7 tok/s` vs `184.6 / 205.3 / 166.2 / 164.5`). On a 2021 M1 Max 32 GB, it still runs at `61.1 tok/s` decode and `507 tok/s` prefill at 4.2k.
- On **NemoChonk-Flash 422B**, **STQ `PAIR1` 2.4bpw** (`111.8 GiB` vs `179.8 GiB` MXFP4) saves 68 GiB, hits **97–98% of MXFP4 NAX prefill** (`1,952` vs `2,018` at 8k), beats MXFP4 on Non-NAX prefill (`652` vs `587`, `+11%`) and decode (`84.4` vs `80.6`; `99.0 tok/s` at 4k with MTP), and streams on a 128 GB Mac at `39.0 tok/s`.

To break down how much the 4-group `M = 1` loader and `16×32×32` Metal 4 NAX kernels contributed on top of earlier `PAIR1`, here is the back-to-back paired A/B from `v1.11.2` on a **64-core Apple M5 Ultra** (4k code prompts, 128 generated tokens, locked at 1600–1620 MHz):

| Model Pack (M5 Ultra 64c, 4k code) | Mode | Prefill (Before → After) | Decode (Before → After) |
|---|---|---:|---:|
| Chonk Flash 422B · 2.4bpw | NAX `--no-mtp` | `1,610 → 1,820` (**+13.0%**) | `52.5 → 53.9` (**+2.7%**) |
| Chonk Nano 95B · 2bpw | NAX `--no-mtp` | `4,804 → 5,393` (**+12.3%**) | `147.5 → 145.6` *(M5 Max prefill `3,348 → 3,760`, +12.3%)* |
| Chonk Nano 95B · 2.75bpw | NAX `--no-mtp` | `4,883 → 5,413` (**+10.9%**) | `137.8 → 146.1` (**+6.0%**) |
| DeepSeek-V4.1 · 2.7bpw | NAX `--no-mtp` / MTP | `3,195 → 3,385` (**+5.9%**) | MTP `109.1 → 111.9` (**+2.6%**) |
| DeepSeek-V4.1 · 1.75bpw | NAX `--no-mtp` | `3,340 → 3,498` (**+4.7%**) | `72.5 → 74.4` (**+2.6%**) |
| DeepSeek-V4.1 · 1.75bpw / 2.7bpw | Non-NAX (M1–M4 path) | `+0.5%` / `+1.4%` | `75.0 → 78.4` (**+4.5%**) / MTP `112.9 → 117.5` (**+4.1%**) |

At the kernel level, GPU trace diffs showed the routed INT8 NAX gate/up and down-projection kernels dropping by **29.3%** and **25.5%**, sparse DeepSeek prefill speeding up **1.97×**, and single-token routed GEMV latency falling **6.8%**—followed by another `+3.2%` on M5 prefill and `+1.2%` on M1 decode from the 64-bit funnel shift.

---

## 5. K-Tables, Fractional Rates to 1/16 bpw, and Per-Expert Allocation

Up to that point, every trellis format used the exact same recipe whether you were squeezing a model down to its bare bones or giving it plenty of room to breathe—a bit like trying to pack both a tiny daypack and a moving van with the same single cardboard box. Inside a giant model made of hundreds of specialist sub-networks, some parts do heavy lifting on almost every question while others barely wake up. Forcing all of them onto the same rigid setting wastes memory you could give to the parts that actually matter.

EXL3 hardcodes one multiplier and mask across every bitrate (`MCG`: `0xCBAC1FED` / `0x8FFF8FFF`; `MUL1`: `0x83DCD12D`). A single constant is a compromise: at `K = 1.5`, a `PAIR1` step only chooses among $2^3 = 8$ branches and wants tighter core density (`mask0 = 0x8ED78C13`, `rot = 3`, $M_{\max} = 2.734$); at `K = 4.0`, it has $2^8 = 256$ branches and wants finer mantissa resolution and wider tails (`mask0 = 0x8F408FA0`, `rot = 19`, $M_{\max} = 3.719$).

STQ splits that constant into an immutable, SHA-256 digest-pinned **K-table** keyed by the tile's halfword count $n = 16K$:

| Table | Codebook | Window | Rows ($n$) | Rates ($K$ bpw) | Digest |
|---|---|---|---|---|---|
| `pair1-w16-v1` | `pair1` | `16`, `18`, `"16+18"` | 21 (`24..64`) | `1.500..4.000` | `c089b4eb` |
| `spec1-w16` | `spec1` | `8..16` | 57 (`16..128`) | `1.000..8.000` | `a8acacfc` |
| `spec1-w15` | `spec1` | `8..16` | 57 (`16..128`) | `1.000..8.000` | `37f72431` |

Because `N` is a compile-time template argument (`trellis_pair_row_at(N)`), the per-rate constants fold into immediate operands with zero runtime lookup cost vs. hardcoded constants (`1.000×` across all 21 rates). Per-rate specialization cuts `PAIR1` MSRE by `−0.54%` to `−0.93%` across all 21 rates over fixed integer-K constants (`−1.70%` KLD on MiniCPM5-1B at K3).

### Fractional Rates up to 1/16 bpw — Per Expert or Per Tensor

Each `16×16` tile holds 256 weights in $n$ 16-bit halfwords (`16n` bits), giving:

$$K = \frac{16n}{256} = \frac{n}{16}\;\text{bpw}$$

That puts the format on a **1/16 bpw (`0.0625 bpw`) grid**. Weight $t$'s window ends at bit $\lfloor (t+1)n / 16 \rfloor$, so the fresh-bit schedule derives purely from $n$ with no side metadata. Shipping Metal kernels align each stored matrix to even $n$ (`1/8 bpw` per bank) so every tile is a whole multiple of 32-bit `uint` words ($W_{\text{words}} = n/2$), while asymmetric projection pairing (`gate/up` vs `down`) and budget planning work in exact **1/16 bpw** units.

- **Per-tensor rates:** Dense layers carry independent `(n, codebook, table, window)` entries in `stq_tensors` (for example, `lm_head` at K6 `SPEC1`, attention at K5 `SPEC1`, MLP at K3 `PAIR1`).
- **Per-expert rate groups (`.gN`):** Inside each MoE layer, STQ supports up to 32 contiguous expert rate groups ordered by `(gate_up_rate, down_rate)` with router rows pre-permuted to match, letting per-expert rate allocation hit targets like `1.75`, `2.25`, `2.40`, `2.70`, or `2.75 bpw`.
- **Single-dispatch mixed-rate execution:** At load time, all groups in a layer flatten into one `Ragged` buffer with a 32-byte metadata row per expert. The `M = 1` pair kernel switches once per threadgroup on `(gate_n, up_n)`, adding only **1.3%–3.1%** overhead across 12–21 distinct rate classes (compared to `16.5–18.7×` slower for separate masked passes).

---

## 6. Lean 4 Verification (170 Theorems, 0 `sorry`)

Bit-packed formats fail quietly: one off-by-one wrap shift at a fractional rate, or a single codeword out of 262,144 that rounds to `+128` and wraps to `-128` in `int8`.

We formalized the core codec bit-extraction, SWAR, INT8 transcode, INT32 accumulator, and Hadamard butterfly math in **Lean 4.37.0** ([`lean/`](../lean/)) using `bv_decide`—**170 public theorems, 0 `sorry`, 0 custom axioms**. That work wasn't just rubber-stamping: it caught an odd-rate contract gap in bitset membership checks, proved `O(1)` bitmask ceilings so we could drop a 262,144-step cold-start scan, and eliminated 64-bit intermediates in `PAIR1-W18` NAX loads.

---

## 7. Adoption Across NVIDIA (Basalt) and Apple Silicon (Sushi)

In early December 2026, **Basalt** (`v0.7.2+` / `v0.8.0+`) added native STQ `PAIR1` support for NVIDIA GPUs (Blackwell, Ada, and consumer RTX cards), and community quantizers (`florian862-art`, `svpak`, `aesoteric`, `Xylolabs`, `nokeepai`, and others) started shipping single-file `.basalt` STQ packs alongside our Apple Silicon Sushi packs.

![STQ Adoption Across NVIDIA Basalt and Apple Silicon Sushi](assets/stq-pair1-ecosystem-adoption.png)

Querying the Hugging Face Hub API on **December 24, 2026**—17 days after the first Basalt STQ release (`2026-12-07`)—gives **3,048,952 verified downloads across 88 STQ repositories** (strictly filtering out unrelated multilingual models that carry the ISO 639-3 `stq` language code for Saterland Frisian):

- **Basalt STQ (NVIDIA CUDA):** **2,881,788 downloads** across **21 repos** in 17 days, led by `florian862-art/Qwen4-35B-A3B-STQ-Basalt` (**1,001,263**), `florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt` (**953,651** in 8 days), `florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt` (**278,614**), `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt` (**231,933** in 4 days), and `svpak/Qwen4-35B-A3B-Abliterated-STQ-2.25bpw-8GB-Basalt` (**155,614**).
- **Sushi STQ (Apple Silicon):** **167,164 all-time downloads** (**121,037** in the past 30 days) across **67 repos**, spanning DeepSeek-V4.1-Flash, Qwen4-35B-A3B, Qwen3.8-Flash-Next, NemoChonk-Nano-95B, NemoChonk-Flash-422B, Hy4-Flash, and GLM-5.3-Flash.

---

## 8. Try It

You can run the standalone Python reference codec and verify all 170 Lean 4 codec theorems directly from [`stq-codec`](https://github.com/beamivalice/stq-codec):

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
```

```bash
pip install -e ".[dev]" && pytest -v
bash lean/verify.sh
```

If you want to implement `PAIR1` in another backend (CUDA, ROCm, Vulkan, WebGPU, or an NPU), the decoder is 5 lines of integer + FP16 arithmetic, the 21-row constant table (`c089b4eb`) and pure-Python reference codec are in [`stq_codec/`](../stq_codec/), and the `0.375h` INT8 transcode path is formally verified across every codeword in [`lean/`](../lean/).
