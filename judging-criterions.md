# Judging Poly Graphic Bench · Medium

**16 scenes × (10 aesthetics + 10 engineering) = 320 points.** Score the finished work from one run. The question is how well the delivered scenes look and work when someone explores them. A clean verifier report establishes that the page ran under the verifier's checks. It cannot establish that a bridge connects, a camera stays in frame or a character can finish a level.

This is a supplementary quality rubric, version 1.0. Use [Poly Graphic Bench v1.1.0 at 55fe85c](https://github.com/beamivalice/poly-graphic-bench/tree/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1) as the baseline. Medium selects task 01 in each of the 16 styles. Read the [manifest](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/bench.json) and the exact prompt for each scene. This measures generated graphics work. To isolate the effect of a codec, hold the model, prompt, inference settings, tool budget and judge protocol constant and repeat paired runs.

## Scoring sheet

Use half points only. Score all ten columns independently. Each maximum describes convincing evidence in the sampled views and tests.

| ID | Aesthetic criterion | What earns 2 | What to look for when deducting |
|---|---|---|---|
| A1 | Composition | A readable focal point, deliberate scale and margins | Crowding, accidental cuts, an empty center or a tiny subject |
| A2 | Style and material | The requested visual medium is convincing even close up | Generic primitives, shiny paper, blurry pixels, uniformly flat materials |
| A3 | Light and color | Values, palette and lighting separate forms and depth | Lost shadow detail, washed highlights or muddy silhouettes |
| A4 | Specificity | Recognizable requested subjects and story details work together | A token prop, missing focal detail or an interchangeable setting |
| A5 | Finish across views and time | Secondary views and transitions keep the same care as the opening | Seams, disappearing subjects, popping layers or unfinished backs |

| ID | Engineering criterion | What earns 2 | What to look for when deducting |
|---|---|---|---|
| E1 | Required technique | The requested pipeline actually produces the image | Substitute technique, dead shader, missing pass or unused buffer |
| E2 | Rendering and simulation integrity | Geometry, projection, occlusion and physics hold up | Detached pieces, wrong draw order, clipping or impossible landings |
| E3 | Behavior | Required motion, state changes, input and autonomy work | Frozen animation, broken pause, missed handoff or a repeating failed jump |
| E4 | Implementation | Understandable code, suitable reuse and responsive execution | Rebuilding a large tree each tick, repeated costly work, opaque app code or stalls |
| E5 | Reliability | Clean load, correct hooks and metadata, capture mode and requested resizing work | Runtime exceptions, misleading counts, extra dependencies or controls in capture |

| Mark | Decision rule | Example for a required interaction |
|---:|---|---|
| 0 | Absent or unusable | No input path or observable response |
| 0.5 | Some machinery works but a major failure defeats the goal | The runner moves, then fails the same required gap indefinitely |
| 1 | Partly delivered with a substantial limitation | Steering works in only one direction |
| 1.5 | Strong with a repeatable limited defect or a specific verification gap | Turns and jumps work, but pause leaves a moving layer |
| 2 | Convincing across the applicable checks | The runner progresses unaided and yields promptly to manual controls |

**Adding the marks.** A = A1 + … + A5. E = E1 + … + E5. The task earns A + E out of 20. Sum 16 tasks without weighting or rounding. Report both subtotals out of 160, the total out of 320 and 100 × total / 320 rounded to one decimal place. Keep equal totals tied. Preserve full precision for ranking.

- Apply the same standards to a quiet ink painting and a busy 3D scene. E3 on a painting means the requested ambient motion. Do not demand a free camera or input the prompt never requested.
- Distinguish a visual symptom from a technical cause. A dark but correctly rendered rear panel can lose A3 alone. If a wall hides the entire object, the loss of visual continuity affects A5 and independently verified occlusion affects E2. Avoid deductions across unrelated columns.
- Keep a pending judgment blank. Withhold the run total until all 16 decisions are complete. A confirmed missing deliverable in a declared final run earns ten zeros with a written reason. If code exists but the page fails, score only demonstrated properties. If the harness caused the failure, repair the environment and retry before judging.
- Record cost, first-pass success, repairs, tokens, time and verifier FPS separately. There is no automatic reward for verbosity, high object counts or a particular framework. No repairs penalty applies to the final artifact.

## Inspection protocol

### 1. Establish the test conditions

1. Record the run identifier, exact prompt revision, source path and SHA-256 of every submitted HTML file. Preserve originals and prior evidence. Use a disposable working copy for instrumentation or any verifier that writes reports.
2. Follow the [runner guide](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/AGENT_GUIDE.md). Run `python3 verify_gallery.py --root <run-copy> --mode medium` from that checkout. Record blank frames, stack violations, page errors, console errors, failed assets and callback rate. Check local dependency availability before attributing an error to the scene.
3. Use a fresh isolated Chromium context per submission, 1280 × 720 CSS pixels, device scale 1, normal time and the same graphics backend. Record browser build, GPU/backend, viewport and dependency policy. Allow only the dependencies the task permits. A pinned local copy can preserve the original import URL. Keep the tab visible.
4. Shuffle candidates within each task and conceal model names where practical. Judge the art before reading implementation or resource cost. Keep a record of any visible badges. Use the same exposure time and tests for every run.

### 2. Capture a sequence, then inspect at full size

**Save at least four distinct observations per task.** Record view purpose and input or elapsed time beside each image. Keep surprising failures and the recovery view. Inspect the actual image at 100% and compare matching views side by side. Never replace a failure with a preferred angle.

| Scene | First pass | Stress and recovery |
|---|---|---|
| Free orbit | Opening, raised oblique, opposite side, true rear, close detail | Check near geometry and silhouettes, then pull back and reset if supported. Verify the rear by visible landmarks. Repeat with a larger or smaller drag when rotation speeds differ. |
| Bounded stage | Center, both allowed extremes, elevated or close view | Stay within intended limits. Click a visible target. Save just before, about 180 ms after and about 480 ms after. Retry on the moving target before calling it broken. |
| Discrete rotations | Capture 0°, 90°, 180° and 270° after settling | Compare water, depth and joins. Pause, take two separated frames, resume and check for recovery. |
| Fixed composition | Capture after settling and near 2, 4 and 7 seconds | Compare moving details against static layers. Extend to roughly 25 seconds for slow motion or a suspected freeze. |
| Game or vehicle | Observe untouched autopilot, a later state, left input and the opposite input | Follow the autonomous path for about 25 seconds before takeover on a fresh run. Test the requested action key, release and observe the response. |
| Responsive scene | Preserve a baseline at 1280 × 720 | Resize to 854 × 480 and 1024 × 768. Check clipping, aspect, margins and hit targets, then restore the original viewport. |

Drag from a clear part of the canvas, release and let damping settle. Inspect a real far side even if auto-orbit is slow. For a fixed view use time, modes and interactions as the additional observations. Reproduce a severe failure after reload with a second sequence. Distinguish a temporarily occluded object, a repeatable defect and an unavailable check.

### 3. Trace the code and test the claim

- Follow initialization → data construction → draw or simulation loop → final presentation. Locate the actual pass, draw call or update. A named function, material declaration or reported count is a lead. Verify that the output uses it.
- Trace an input from its listener through state to the visible change. Compare before and after. If an overlay intercepted the click or a moving target was missed, retry with controls visible. Record an inconclusive test honestly.
- On a separate run after warm-up, sample approximately 60 animation intervals. Record the denominator. Count relevant WebGL calls, Canvas copies/readbacks or DOM mutations and inspect the code responsible. Compare like pipelines. A callback is neither a rendered frame nor a GPU timing measurement. A high count alone does not determine E4.
- Check the normal page and `?capture=1`. Inspect `window.__POLY_BENCH__`, readiness, style, task, special counts and the HUD toggle in both directions. A subtle allowed badge may remain. The baseline accepted a matching legacy `world` alias for task identity. Record that exception if used.
- Record a file and line or function, an observable consequence and the criterion it supports. For a long simulation use a temporary read-only state probe and confirm the visible behavior in the untouched version. Retain timestamps and positions when available.

## What to inspect in each of the 16 tasks

The links point to the original Medium prompts. Use them to settle questions about required features.

| Prompt | Visual anchors | Test | Code to trace |
|---|---|---|---|
| [01 Sandstone sanctuary](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/01_glsl_sdf_raymarch/01_sunlit-sandstone-sanctuary.md) | SDF arches, columns and mirrored altar | Elevate, orbit to either side, zoom, then double-click to reset. | Fullscreen triangle, distance fields, AO, soft shadows and a second reflection march |
| [02 Fjord lighthouse](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/02_lowpoly_procedural_mesh/01_nordic-fjord-lighthouse.md) | Facets, shoreline, boat and sweeping beam | Inspect water and pier from above and check the back of the island. | Non-indexed colored geometry, two or more custom shaders, tone mapping |
| [03 Rainy station](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/03_ps1_pixel_textured_3d/01_rainy-yugure-station.md) | Pixel textures, shop, platform, train and rain | Orbit past the canopy and check the camera path through buildings. | Nearest canvas textures, 480 by 270 render target, ordered dithering |
| [04 Aqueduct](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/04_isometric_vector_svg/01_terracotta-aqueduct-courtyard.md) | Crossed arches, channels and wheel | Press R three times, then Space. Compare two paused frames. | Inline SVG, 30-degree isometric projection, painter’s sort |
| [05 Coastal highway](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/05_mode7_surface_racer/01_synthwave-coastal-highway.md) | Striped sun, palms, grid, beach and car | Watch autopilot, then hold Left with Space and steer right with D. | 320 by 180 typed pixels, dithered sky, scanlines and depth sorting |
| [06 Karst river](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/06_sumie_ink_wash_scroll/01_guilin-karst-mist.md) | Layered ink, mist, cranes and lantern boat | Compare the boat, birds and haze across several seconds. | Cached paper and washes, dynamic mist and brush details |
| [07 Theme park](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/07_sprite_stacking_25d/01_stack-rollercoaster-theme-park.md) | Distinct rides, tracks, train and midway | Switch day, dusk and night. Raise slice spread and inspect occlusion. | Typed stacks, shared depth and ID buffers, dithering, silhouette and spread |
| [08 Cycladic village](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/08_webgl_voxel/01_santorini-windmill-terrace.md) | Terraces, blue domes, boats and sails | Check the underside, rooftops and back for holes or floating parts. | At least 30,000 visible voxels, interior culling, instancing and shadows |
| [09 Toon windmill](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/09_cel_shaded_3d/01_windwaker-cliff-windmill.md) | Readable sails, cottage, ink and foam | Inspect shadow side, sail motion and outline continuity on orbit. | Band shader, cool shadows, Fresnel rim and inverted hull |
| [10 Sky ruins](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/10_cel_shaded_2d_platformer/01_cel-2d-sky-ruins-platformer.md) | Ink silhouettes, scarf, stars, wheel and springs | Trace about 25 seconds of AI travel. Test movement and jump takeover. | Cached parallax, collisions, gravity and autonomous travel |
| [11 Autumn koi](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/11_sumie_graphic_botanical/01_autumn-koi-sanctuary.md) | Five koi, ripples, leaves and seal | Track fish spacing, changes in heading and clipping at the bank. | Cached paper, layered ink, individual fish paths and fins |
| [12 Winter cottage](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/12_storybook_watercolor/01_watercolor-winter-cottage-moon.md) | Moon, glowing windows, soft snow and pines | Compare smoke, glow and snowfall over time against the static layers. | Layered translucent washes on cached paper without harsh outlines |
| [13 Rescue flight](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/13_mode7_aerial_flight/01_mode7-rescue-helicopter-archipelago.md) | Rear aircraft, rotors, islands and helipad | Check roll in opposite turns, especially ships and shoreline alignment. | Typed framebuffer, banked scanlines, dither and sorted landmarks |
| [14 Paper meadow](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/14_paper_mario_25d/01_paper-mario-storybook-meadow.md) | Folded bridge, cut borders, three walkers | Drag to each bound, then test a click for a hop or a flip. | Paper layers, shadows and Y-axis flips in Three.js or Canvas 2D |
| [15 Snowglobe](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/15_svg_animated_greeting_card/01_svg-xmas-snowglobe-card.md) | Foil, legible banner, snow and sleigh | Trigger shake and compare the response. Resize the card. | Inline vector artwork, responsive viewBox and transient sparkle animation |
| [16 Rangefinder](https://github.com/beamivalice/poly-graphic-bench/blob/55fe85c50d9f96e3c7b4d62a24b87baa91a7a0f1/styles/16_threejs_photorealistic_3d/01_pbr-vintage-brass-camera.md) | Leather, knurling, glass, dials and brass trim | Inspect top, rear and oblique lens, then zoom and resize. | Physical materials, IOR, transmission, softbox PMREM and ACES |

## Worked examples from a Medium review

Each vector follows the column order above. These examples are anonymized so they can be used for calibration before revealing a new run's identity.

| Observation | A1–A5 | E1–E5 | A | E | Total |
|---|---|---|---:|---:|---:|
| Paper meadow · complete stage | 2 / 2 / 2 / 2 / 2 | 2 / 2 / 2 / 2 / 2 | 10 | 10 | **20** |
| Aqueduct · DOM churn | 2 / 2 / 2 / 2 / 1.5 | 2 / 2 / 2 / 1 / 2 | 9.5 | 9 | **18.5** |
| Rangefinder · shadow detail | 2 / 2 / 1.5 / 2 / 2 | 2 / 2 / 2 / 2 / 2 | 9.5 | 10 | **19.5** |
| Rangefinder · rear occlusion | 1.5 / 2 / 1.5 / 2 / 0.5 | 2 / 0.5 / 2 / 2 / 2 | 7.5 | 8.5 | **16** |
| Sky ruins · AI loop | 1.5 / 1.5 / 1.5 / 2 / 1 | 2 / 1 / 0.5 / 2 / 2 | 7.5 | 7.5 | **15** |
| Theme park · missing terrain | 0.5 / 0.5 / 1 / 0.5 / 0 | 1 / 0 / 0.5 / 1.5 / 2 | 2.5 | 5 | **7.5** |

- **Paper meadow.** Individual walkers, white edges and footlights held up at both limits. The permitted Canvas implementation bounded the projection, narrowed the cutout through its turn and made the bridge character hop on click.
- **Aqueduct.** All four rotations remained coherent. The SVG loop replaced the world markup and added 97,356 DOM nodes over 61 callbacks. That avoidable reconstruction brought E4 to 1 even though the scene looked strong.
- **Rangefinder, two outcomes.** In the first, rear leather lost detail in shadow. A3 dropped half a point. In the second, orbiting behind a double-sided studio wall hid the whole camera on two trials. Rotating farther restored it. A5 and E2 each fell to 0.5. The orbit control itself worked, so E3 stayed at 2.
- **Sky ruins.** The character repeatedly fell near world x = 1,080 and restarted near 800. Manual jumping worked. The trace and the visible reset supported a low autonomy mark despite lively movement.
- **Theme park.** Typed buffers were present, but detached rides floated over missing ground. Three widely separated daytime frames were identical while callbacks continued. That distinguishes partial technique credit from failures of depth and animation.

## Handing off to the next judge

Use one row per run and task. Preserve the raw marks, the original notes and links to the tested version. The following line is a suggested table header.

```text
run_id,task_id,source_sha256,judge,review_date,rubric_version,A1,A2,A3,A4,A5,E1,E2,E3,E4,E5,visual_observation,technical_observation,source_lines,views,limitations
```

1. Score a strong, a mixed and a weak example independently. Compare the ten individual marks with the anchors. Discuss the largest discrepancy against a screenshot or code path before judging new work.
2. Review close results by task. If judges differ by a full point on one criterion or two points on a task, repeat that test and record the resolution. Keep earlier judgments and the reason for any revision.
3. Check for 16 unique task IDs, exactly ten legal marks per task, intact source hashes and evidence for both axes. Recompute totals from marks. Show the per-task table alongside the leaderboard so a single severe failure stays visible.
4. Report the evidence limitations, the number of independent runs and judges, and the environment. Keep archives distinct from current submissions. A narrow difference from one review is weak evidence of a stable model advantage.
