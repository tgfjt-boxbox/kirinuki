Edge recall is the share of IPN Hand's hand mask within 3 px of its outline that the person mask covers, averaged
over clips; xor_px is the pixels that change between consecutive masks. ± is the SE of the paired difference over
clips, and more/less count the clips where the configuration's value is higher/lower.

| run | clips | config | edge − base | more / less | edge − 6f_every3 | more / less | xor_px − base |
| --- | --- | --- | --- | --- | --- | --- | --- |
| throw | 689 | 6f | +0.0113 ± 0.0015 | 441 / 228 | +0.0005 ± 0.0004 | 254 / 239 | +22 ± 19 |
| throw | 689 | 6f_every3 | +0.0108 ± 0.0015 | 439 / 229 | +0.0000 ± 0.0000 | 0 / 0 | -32 ± 18 |
| throw | 689 | 6fm | +0.0285 ± 0.0014 | 655 / 0 | +0.0177 ± 0.0009 | 645 / 20 | -45 ± 12 |
| throw | 689 | s3fm | +0.0211 ± 0.0014 | 457 / 0 | +0.0103 ± 0.0012 | 462 / 208 | +9 ± 13 |
| throw | 689 | s3fmh | +0.0194 ± 0.0013 | 439 / 0 | +0.0086 ± 0.0012 | 443 / 225 | +6 ± 12 |
| point | 842 | 6f | +0.0028 ± 0.0012 | 442 / 298 | +0.0001 ± 0.0003 | 198 / 206 | +40 ± 16 |
| point | 842 | 6f_every3 | +0.0028 ± 0.0012 | 447 / 292 | +0.0000 ± 0.0000 | 0 / 0 | +6 ± 16 |
| point | 842 | 6fm | +0.0215 ± 0.0010 | 729 / 0 | +0.0188 ± 0.0010 | 713 / 23 | -19 ± 11 |
| point | 842 | s3fm | +0.0228 ± 0.0011 | 609 / 0 | +0.0200 ± 0.0012 | 642 / 132 | +58 ± 16 |
| point | 842 | s3fmh | +0.0183 ± 0.0010 | 568 / 0 | +0.0155 ± 0.0011 | 591 / 151 | +20 ± 10 |
