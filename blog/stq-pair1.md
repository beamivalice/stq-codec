# Escaping the ALU Wall: STQ Codec

*2026-12-24 · Updated 2026-12-26 · Sushi `v2.0` · Theinruj Toranavikrai (`@beamster`)*

I had a rule of thumb for how fast a big mixture-of-experts model should run on my Mac. Take the memory bandwidth and divide it by the size of the weights I need to read for one token.

Then I got EXL3 running in Sushi (Full credit to Turboderp who invented this). Going from 4 bits per weight (bpw) to 2 cut the weight traffic in half. I wasn’t expecting twice the speed, but I was expecting a lot more than I got.

I profiled it on an M1 Max and an M5 Max. Both hit the same limit. The GPU’s arithmetic units were so busy turning bits back into weights that I couldn’t use all that bandwidth.

I liked the quality I was getting from EXL3 at low bitrates, so I kept the trellis and started taking instructions out of the decoder. That’s how I ended up writing Sushi Trellis Quant (STQ).

## The second multiply

The nice thing about a trellis is that neighboring weights share bits. Even at 2 bpw I can read a 16-bit window for each weight. I just slide it forward two bits at a time.

EXL3’s `MCG` decoder multiplies that window by a constant, then uses a mask and an XOR to make two FP16 numbers. Add them together and you’ve got one weight.

The first thing I tried was dropping the XOR. It brings the two numbers close to ±1. With a different mask I could leave them tiny and scale the result up by exactly 4096. In a dot product that’s one multiply at the end of the loop.

I can’t put it off any longer than that, though. I need to scale the FP32 sum before I write it back to FP16 or I lose small values to underflow.

That version is called `SPEC1`. I still use it for embeddings and the output layer.

I was still doing a 32-bit multiply for every weight and masking off a lot of the result. Could I get a second weight out of the same multiply?

![How MCG and PAIR1 decode two weights from the same bitstream layout](assets/stq-pair1-decode-pipeline.png)

That worked well enough that I built `PAIR1` around it. I read just the window ending at the second weight (`cw.y`), multiply once and apply two masks. Rotating the product by 3 or 19 bits before the second mask gives me a different set of bits to work with.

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

I originally used `metal::rotate` for `p_rot`. `@odokododok` contributed the version above, which duplicates `p` and shifts it. That compiles to a single extract on Apple Silicon and bought us 3.2% on M5 prefill and 1.2% on M1 decode.

## Why I use a wider window at 3 bpw (bits per weight)

At 2 bpw, the [encoder](../stq_codec/encode.py) picks two weights at a time, so the 16-bit window moves forward four bits per step. The twelve bits that carry over give the trellis 4,096 possible states. At 4 bpw, only eight bits carry over. That leaves 256 states.

![Decode latency on M5 Max and reconstruction error relative to MCG across 21 rates](assets/stq-pair1-speed-vs-quality.png)

The plot on the right is why I didn’t stick with a 16-bit window everywhere. From 1.5 to 2.625 bpw, `PAIR1` reconstructed the weights a little more accurately than `MCG`. By 3 bpw it was worse.

In `16+18` mode I switch from a 16-bit window (W16) to an 18-bit window (W18) at 3 bpw. That quadruples the number of states. The file stays the same size because those bits are already there.

I tune the masks and multiplier for each rate and compile them into the Metal kernels. [Python and Bento](../README.md#choosing-a-pair1-table) cover 1 to 5 bpw in steps of ⅛.

## Two bytes per lane

Swapping `MCG` for `PAIR1` cut the time for a matrix-vector multiply from 49.1 to 45.2 µs on the M5 Max at 2 bpw. That’s about 8%. We still spent quite a bit of time getting those windows into registers.

At 2 bpw, a 16×16 tile takes 64 bytes. Split that across 32 GPU lanes and each lane gets two bytes, enough for eight weights. To decode them I need four overlapping 16-bit windows spanning 28 bits in all.

I could load another word from memory, but the previous lane has already loaded the twelve bits I’m missing.

```metal
const uint a = ((const device ushort *)words)[lane ^ 1u];
const uint v = (simd_shuffle_rotate_up(a, 1u) << 16u) | a;
return uint4(extract_bits(v, 12u, 16u), extract_bits(v, 8u, 16u),
             extract_bits(v,  4u, 16u), a);
```

One shuffle gives me all four windows at offsets 12, 8, 4 and 0. I didn’t even need a special case for lane 0. It gets the bits from lane 31.

At fractional rates the offsets get messier. Here are the four loaders we shipped in `v1.11.2`.

![Four PAIR1 loaders and model throughput in Sushi v1.11.2](assets/stq-pair1-m1-shortcut.png)

## Decode speed

I timed one synthetic MoE layer on my 64-core M5 Ultra. With W18, going from 4 to 4.125 bpw used to cost me nearly 4 µs. Why so much for an extra eighth of a bit?

Each lane handles eight weights. At 4 bpw it advances exactly one 32-bit word. At 4.125 bpw it advances 33 bits. I was loading a third word that the previous lane already had.

[Sharing that word](https://github.com/beamivalice/sushi/pull/1567) cut W18 decode time by **9.8% to 10.7%** across the eight rates above 4 bpw. In the [same tests](assets/stq-pair1-w18-comparison.csv), sharing one word between two lanes at 2 bpw cut W18 latency by 26.6%. W16 was still faster there.

![Single-token PAIR1 decode on a 64-core M5 Ultra. W18 took 29.62 µs per routed layer at 4 bpw and 30.63 µs at 4.125.](assets/stq-pair1-decode-m5-ultra.png)

I [reran the sweep](assets/stq-pair1-decode-m5-ultra.csv) with the new W18 table. At 4 bpw I got **29.62 µs** per layer. At 4.125 it took **30.63 µs**. The bigger jump now comes much earlier, between 2.25 and 2.375 bpw.

I used [Sushi’s model kernels](https://github.com/beamivalice/sushi/pull/1570) for all 25 W18 rates and for W16 from 1.625 bpw up. The first five W16 points come from my earlier standalone test on the same Mac.

## Quality

Had I picked the right place to switch to W18? I tried 12,800 sets of constants at each of nine rates from 2 to 3 bpw. I picked the winners on synthetic data, then tested them on 73,728 tiles from 16 Hy4.1-Flash experts.

![W18 has lower reconstruction error at all 17 shared rates from 2 to 4 bpw](assets/stq-pair1-quality.png)

The lines never cross. At the same file size, W18 cut mean squared error by **1.36% at 2 bpw, 2.97% at 3 and 4.45% at 4**. But in all 16 cases where I could give W16 another ⅛ bit, it beat W18 at the lower rate.

Most of that gain at 3 bpw came from the wider window. Keeping W18 and swapping the old v2 constants for the new ones shaved just 0.017% off the error.

Both lines climb because I plotted how far the error sits above the Gaussian reference, `2^(-2K)`. The [raw errors](assets/stq-pair1-quality.csv) fall as you add bits. I haven’t tested a whole model with these rows yet.

## Encode cost

At 2.5 bpw, W18 gave me **1.89% less error**. Two extra bits meant four times as many candidates to score. Why was the search taking ten times as long?

I’d been calculating the same pair of weights at every step. All 262,144 pairs fit in 1 MiB. I [calculated them once](https://github.com/beamivalice/sushi/pull/1572) and shared each lookup across four tiles. That cut W18 from **239.6 to 104.5 seconds per billion weights** at 2.5 bpw. I got the same packed bytes back.

![Bento trellis search on a 64-core M5 Ultra at 2.5 bpw took 23.6 seconds per billion weights with W16 and 104.5 with W18](assets/stq-pair1-encode-m5-ultra.png)

W16 took 23.6 seconds, so I was still paying **4.42×** for W18. With [W16’s shortcut turned off](assets/stq-pair1-encode-m5-ultra.csv), it took 28.2 seconds and the ratio fell to **3.71×**. At the default settings I got below 4× from 3 to 3.375 bpw. At 3.5, W16 gets faster again.

I timed eight batches of 3,072 tiles per rate after warm-up, alternating kernels and running the rates in both directions. Other builds ran on the Mac during part of the test. The times include packing and reconstruction. Loading the model and fitting scales take extra time.

I’d stick with W16 while iterating on a pack at 2.5 bpw. If I’m only encoding once and the file size is fixed, I can ask [Bento and Sushi](https://github.com/beamivalice/sushi/pull/1570) for `pair1-w18-v3`. Old packs keep their own tables.

## Why 0.375?

This is my favorite line in the prefill kernel, simplified to one weight.

```metal
const half q = metal::fma(w_unscaled, inv_sw_h, 0.375h);
```

When Sushi processes a prompt, I want to use the M5’s INT8 matrix units. They can do twice as many multiply-accumulates per cycle as FP16. I’d lose a good chunk of that advantage if I had to decode a whole block of weights, find the largest magnitude and then go back over the block to convert it to INT8.

The masks tell me how big a weight can get, so I can work out the scale (`inv_sw_h`) ahead of time. That leaves the rounding and conversion.

This is where leaving out that multiply by 4096 came in handy again. Around 0.375, the gap between adjacent FP16 numbers is exactly 1/4096. And 0.375 itself is `0x3600`, with a zero in the low byte.

So if the scaled weight rounds to 5, the fused multiply-add gives me `0x3605`. If it rounds to −5, I get `0x35FB`. Either way, the bottom byte is already the signed integer I need.

![FP16 bias, signed byte layout and the six INT8 scale constants](assets/stq-pair1-int8-transcode.png)

What worried me was a weight rounding to 128. The low byte would read as −128, flipping the sign of one of the largest weights in the block. We [proved in Lean](../lean/pair1/Pair1SWAR.lean) that every codeword at the original 21 rates rounds to a value between −127 and 127, so I could leave out the clamp.

On the M5 Max, the INT8 kernel beat FP16 on 28 of the 30 dense projection shapes we tested.

## Back on the Mac

![PAIR1 and MXFP4 memory use, prefill and decode on NemoChonk Nano and Flash](assets/stq-pair1-vs-mxfp4.png)

The result I care about most is in the small print. On a 32 GB M1 Max, I got **61.1 tokens/s** out of NemoChonk-Nano 95B at 4.2k context. The MXFP4 weights alone take 49.1 GiB. At 2 bpw the whole pack fits in 27 GiB.

On the 80-core M5 Ultra I could run both. At 128k context, `PAIR1` generated 189.7 tokens/s and MXFP4 managed 164.5. Reading the prompt was still a little faster with MXFP4, at 5,297 tokens/s versus 5,095.

One reason I still benchmark each rate separately is what happened with the new loader and prefill kernels in `v1.11.2`. On a 64-core M5 Ultra, Nano at 2.75 bpw went from 137.8 to 146.1 tokens/s in decode. At 2 bpw it actually slipped a bit, from 147.5 to 145.6.

I wrote this for my Mac. By December 24, 2.88 million of the 3.05 million STQ downloads on Hugging Face were for NVIDIA GPUs. Basalt had added support just 17 days earlier.

![Hugging Face downloads by repository for Basalt and Sushi on December 24, 2026](assets/stq-pair1-ecosystem-adoption.png)

If you try to reproduce that count, filter out Saterland Frisian. Its language code is `stq`.

## Try it on one tile

You only need Python and NumPy for this part. From the [repo root](../README.md), run `pip install -e ".[dev]"`.

```python
import numpy as np
from stq_codec import decode_tile, encode_tile, folded_fma_i8, int8_weight_scale

tile = np.random.default_rng(0).standard_normal((16, 16)).astype(np.float32)
table = "pair1-w18-v3"
packed = encode_tile(tile, rate=32, table=table)  # 32 halfwords = 2 bpw
assert packed.nbytes == 64

weights = decode_tile(packed, rate=32, table=table, as_float=True)
folded = decode_tile(packed, rate=32, table=table, folded=True)
scale = int8_weight_scale("pair1", rate=32, table=table)
q, bits = folded_fma_i8(folded, scale.inv_sw_h_bits)
assert 0x3581 <= bits.min() <= bits.max() <= 0x367F
```

Run `pytest -v` for the codec tests or `bash lean/verify.sh` to check the [170 theorems](../lean/README.md) with Lean 4.37.0. The [paper](../paper/stq_pair1.tex) has the original benchmarks.
