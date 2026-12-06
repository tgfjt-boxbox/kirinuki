Edge recall is the share of IPN Hand's hand mask within 3 px of its outline that the person mask covers, averaged
over clips; xor_px is the pixels that change between consecutive masks. ± is the SE of the paired difference over
clips, and more/less count the clips where the configuration's value is higher/lower.

| run | clips | config | edge − base | more / less | edge − 6fm | more / less | xor_px − base | xor_px − 6fm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| throw | 689 | 6f_every3 | +0.0108 ± 0.0015 | 439 / 229 | -0.0177 ± 0.0009 | 20 / 645 | -32 ± 18 | +13.0 ± 14.6 |
| throw | 689 | 6fm | +0.0285 ± 0.0014 | 655 / 0 | +0.0000 ± 0.0000 | 0 / 0 | -45 ± 12 | +0.0 ± 0.0 |
| throw | 689 | 6fc100 | +0.0174 ± 0.0013 | 515 / 151 | -0.0111 ± 0.0003 | 0 / 658 | +6 ± 13 | +51.1 ± 1.5 |
| point | 842 | 6f_every3 | +0.0028 ± 0.0012 | 447 / 292 | -0.0188 ± 0.0010 | 23 / 713 | +6 ± 16 | +24.8 ± 13.6 |
| point | 842 | 6fm | +0.0215 ± 0.0010 | 729 / 0 | +0.0000 ± 0.0000 | 0 / 0 | -19 ± 11 | +0.0 ± 0.0 |
| point | 842 | 6fc100 | +0.0106 ± 0.0009 | 514 / 225 | -0.0110 ± 0.0003 | 0 / 728 | +14 ± 11 | +32.8 ± 1.2 |
