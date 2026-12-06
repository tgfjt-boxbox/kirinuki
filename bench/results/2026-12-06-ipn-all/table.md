Recall is the share of IPN Hand's hand mask that the person mask covers, averaged over clips; ± is the SE of the
paired difference over clips, and better/worse count the clips where the configuration covers more/less.

| run | videos | clips | base edge | config | hand − base | edge − base | better / worse (edge) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| throw | 179 | 689 | 0.8329 | 6f | +0.0040 ± 0.0013 | +0.0113 ± 0.0015 | 441 / 228 |
| throw | 179 | 689 | 0.8329 | 6f_every3 | +0.0035 ± 0.0013 | +0.0108 ± 0.0015 | 439 / 229 |
| throw | 179 | 689 | 0.8329 | 6f_every3_lag1 | +0.0036 ± 0.0013 | +0.0106 ± 0.0015 | 447 / 221 |
| throw | 179 | 689 | 0.8329 | s3fm | +0.0095 ± 0.0011 | +0.0211 ± 0.0014 | 457 / 0 |
| point | 176 | 842 | 0.8489 | 6f | +0.0008 ± 0.0014 | +0.0028 ± 0.0012 | 442 / 298 |
| point | 176 | 842 | 0.8489 | 6f_every3 | +0.0006 ± 0.0014 | +0.0028 ± 0.0012 | 447 / 292 |
| point | 176 | 842 | 0.8489 | 6f_every3_lag1 | +0.0007 ± 0.0016 | +0.0030 ± 0.0013 | 446 / 287 |
| point | 176 | 842 | 0.8489 | s3fm | +0.0092 ± 0.0010 | +0.0228 ± 0.0011 | 609 / 0 |

Edge recall minus base, by the background and illumination of metadata.csv.

| run | split | videos | clips | base edge | 6f_every3 − base | s3fm − base |
| --- | --- | --- | --- | --- | --- | --- |
| throw | Background Clutter | 92 | 342 | 0.8337 | +0.0144 ± 0.0028 | +0.0274 ± 0.0024 |
| throw | Background Plain | 87 | 347 | 0.8322 | +0.0073 ± 0.0011 | +0.0150 ± 0.0012 |
| throw | Illumination Dark | 9 | 35 | 0.8735 | -0.0003 ± 0.0067 | +0.0198 ± 0.0048 |
| throw | Illumination Light | 56 | 211 | 0.8369 | +0.0179 ± 0.0039 | +0.0313 ± 0.0035 |
| throw | Illumination Stable | 114 | 443 | 0.8278 | +0.0083 ± 0.0013 | +0.0164 ± 0.0012 |
| point | Background Clutter | 91 | 433 | 0.8637 | +0.0036 ± 0.0016 | +0.0217 ± 0.0017 |
| point | Background Plain | 85 | 409 | 0.8332 | +0.0019 ± 0.0017 | +0.0239 ± 0.0016 |
| point | Illumination Dark | 9 | 43 | 0.8790 | +0.0042 ± 0.0018 | +0.0109 ± 0.0026 |
| point | Illumination Light | 55 | 260 | 0.8555 | +0.0064 ± 0.0028 | +0.0302 ± 0.0023 |
| point | Illumination Stable | 112 | 539 | 0.8432 | +0.0009 ± 0.0013 | +0.0201 ± 0.0013 |

off_6f and xor_px are pixels per scored frame; ± is the SE of the paired difference over clips.

| run | lag | off_6f held − 6f_every3 | off_6f shift − 6f_every3 | off_6f shift − held | xor_px shift − held |
| --- | --- | --- | --- | --- | --- |
| throw (739) | 0 | +0 ± 0 | +2 ± 4 | +2 ± 4 | +40 ± 4 |
| throw (739) | 1 | +220 ± 16 | +218 ± 16 | -2 ± 6 | +47 ± 5 |
| throw (739) | 2 | +313 ± 20 | +302 ± 20 | -11 ± 7 | +41 ± 5 |
| point (930) | 0 | +0 ± 0 | -21 ± 3 | -21 ± 3 | +21 ± 3 |
| point (930) | 1 | +151 ± 11 | +109 ± 10 | -42 ± 5 | +24 ± 4 |
| point (930) | 2 | +215 ± 14 | +181 ± 14 | -33 ± 6 | +22 ± 4 |
