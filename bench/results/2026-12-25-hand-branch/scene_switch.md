# EasyPortrait の連続、標本 0

| model | kind | frames | IoU | < 0.95 | the 4 frames after the cut |
| --- | --- | --- | --- | --- | --- |
| video | slow | 1200 | 0.9660 | 0.185 | - |
| video | fast | 1200 | 0.9467 | 0.255 | - |
| video | cut | 1200 | 0.9607 | 0.195 | 0.9611 |
| default | slow | 1200 | 0.9647 | 0.187 | - |
| default | fast | 1200 | 0.9459 | 0.245 | - |
| default | cut | 1200 | 0.9594 | 0.216 | 0.9600 |

IoU by motion, 1 - IoU of the ground truth with the previous frame's (cuts and first frames left out)

| model | 0-0.01 (551) | 0.01-0.02 (924) | 0.02-0.04 (872) | 0.04-0.08 (371) | 0.08-1 (682) |
| --- | --- | --- | --- | --- | --- |
| video | 0.9648 | 0.9636 | 0.9636 | 0.9542 | 0.9392 |
| default | 0.9631 | 0.9621 | 0.9625 | 0.9524 | 0.9391 |

IoU on each frame after the cut (frame 12 is the new person's first)

| model | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video | 0.962 | 0.962 | 0.960 | 0.960 | 0.962 | 0.962 | 0.963 | 0.963 | 0.966 | 0.967 | 0.966 | 0.966 |
| default | 0.961 | 0.961 | 0.959 | 0.960 | 0.960 | 0.961 | 0.962 | 0.963 | 0.966 | 0.968 | 0.963 | 0.963 |

# EasyPortrait の連続、標本 1

| model | kind | frames | IoU | < 0.95 | the 4 frames after the cut |
| --- | --- | --- | --- | --- | --- |
| video | slow | 1200 | 0.9568 | 0.212 | - |
| video | fast | 1200 | 0.9541 | 0.223 | - |
| video | cut | 1200 | 0.9541 | 0.229 | 0.9520 |
| default | slow | 1200 | 0.9558 | 0.234 | - |
| default | fast | 1200 | 0.9537 | 0.250 | - |
| default | cut | 1200 | 0.9517 | 0.247 | 0.9494 |

IoU by motion, 1 - IoU of the ground truth with the previous frame's (cuts and first frames left out)

| model | 0-0.01 (663) | 0.01-0.02 (899) | 0.02-0.04 (836) | 0.04-0.08 (347) | 0.08-1 (655) |
| --- | --- | --- | --- | --- | --- |
| video | 0.9562 | 0.9571 | 0.9547 | 0.9558 | 0.9509 |
| default | 0.9551 | 0.9556 | 0.9523 | 0.9556 | 0.9506 |

IoU on each frame after the cut (frame 12 is the new person's first)

| model | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video | 0.953 | 0.954 | 0.952 | 0.949 | 0.948 | 0.950 | 0.949 | 0.950 | 0.949 | 0.945 | 0.945 | 0.946 |
| default | 0.952 | 0.950 | 0.950 | 0.946 | 0.947 | 0.948 | 0.946 | 0.946 | 0.947 | 0.943 | 0.945 | 0.943 |

