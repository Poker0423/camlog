Log accuracy of the five training seeds of the frozen specialist config (seeds 0-4; seeds 3 and 4 trained after the headline evaluation, nothing re-tuned). sd is over seeds (training noise only). Source: `docs/stats/seed_spread.json`.

| set | Log clips | seeds 0 / 1 / 2 / 3 / 4 | mean | sd | min - max |
|---|---|---|---|---|---|
| `real_dev` | 65 | 0.200 / 0.185 / 0.200 / 0.185 / 0.200 | 0.194 | 0.008 | 0.185 - 0.200 |
| `real_test` | 265 | 0.158 / 0.166 / 0.185 / 0.143 / 0.196 | 0.170 | 0.021 | 0.143 - 0.196 |
| `synth_scene` | 550 | 0.255 / 0.238 / 0.256 / 0.245 / 0.276 | 0.254 | 0.014 | 0.238 - 0.276 |
| `reencode` | 66 | 0.227 / 0.288 / 0.197 / 0.242 / 0.273 | 0.245 | 0.036 | 0.197 - 0.288 |
| `real_chart` | 30 | 0.600 / 0.533 / 0.567 / 0.567 / 0.133 | 0.480 | 0.195 | 0.133 - 0.600 |
| synthetic validation (`camera` arm) | - | 0.445 / 0.497 / 0.435 / 0.468 / 0.438 | 0.457 | 0.026 | 0.435 - 0.497 |
