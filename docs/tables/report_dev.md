Dev slice: 65 Log and 19 not-Log clips, both models at medium effort; Opus ran 2 option orders, Sol 1. 95 % clip-bootstrap CIs. Source: `docs/stats/dev.json`.

| arm | Opus Log acc | Sol Log acc | Opus not-Log recall | Sol not-Log recall | Opus probe: abstains | Sol probe: abstains |
|---|---|---|---|---|---|---|
| frames only | 0.100 [0.038, 0.169] | 0.185 [0.092, 0.277] | 0.684 | 0.947 | 0.000 | 0.200 |
| + measurement tools | 0.177 [0.100, 0.262] | 0.108 [0.046, 0.185] | 0.684 | 0.789 | 0.000 | 0.508 |
| + tools + specialist | 0.223 [0.131, 0.323] | 0.292 [0.185, 0.400] | 0.816 | 0.947 | 0.000 | 0.154 |
| Specialist, mean of 3 seeds | 0.195 [0.113, 0.287] |  | 0.947 |  | n/a |  |
| Formula baseline (training-free) | 0.062 [0.015, 0.123] |  | 0.000 |  | n/a |  |
