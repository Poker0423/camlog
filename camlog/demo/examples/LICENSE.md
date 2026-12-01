# Example clips: source and licence

The nine frames in this directory (three clips of three frames) are **not** CameraLogBench data. They are renders
made by camlog itself (`scripts/make_demo_examples.py`, `camlog.synth.render.Renderer`, `camera` arm) from three
HDR panoramas published by [Poly Haven](https://polyhaven.com) under **CC0 1.0** (public domain dedication,
<https://creativecommons.org/publicdomain/zero/1.0/>):

| clip | panorama | rendered with |
|---|---|---|
| `piazza_slog3_{1,2,3}.webp` | [piazza_san_marco](https://polyhaven.com/a/piazza_san_marco) | Sony S-Log3 (`sony_slog3`) |
| `cafe_logc3_{1,2,3}.webp` | [medieval_cafe](https://polyhaven.com/a/medieval_cafe) | ARRI LogC3 (`arri_logc3`) |
| `pines_display_{1,2,3}.webp` | [misty_pines](https://polyhaven.com/a/misty_pines) | display rendering, not Log (`not_log`) |

`examples.json` records the seed, view angles and curve of each clip. The panoramas are in the specialist's
validation split, so it never trained on these scenes, and none of them was used to build the benchmark's synthetic
set. The renders are offered under the same terms (CC0 1.0); camlog's code is Apache-2.0.
