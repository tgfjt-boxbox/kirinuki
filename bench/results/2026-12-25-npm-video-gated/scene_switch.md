# EasyPortrait の連続、標本 0

| model | kind | frames | IoU | < 0.95 | the 4 frames after the cut |
| --- | --- | --- | --- | --- | --- |
| video | slow | 1200 | 0.9667 | 0.175 | - |
| video | fast | 1200 | 0.9467 | 0.246 | - |
| video | cut | 1200 | 0.9610 | 0.187 | 0.9611 |
| default | slow | 1200 | 0.9651 | 0.188 | - |
| default | fast | 1200 | 0.9457 | 0.247 | - |
| default | cut | 1200 | 0.9594 | 0.211 | 0.9599 |

IoU by motion, 1 - IoU of the ground truth with the previous frame's (cuts and first frames left out)

| model | 0-0.01 (551) | 0.01-0.02 (924) | 0.02-0.04 (872) | 0.04-0.08 (371) | 0.08-1 (682) |
| --- | --- | --- | --- | --- | --- |
| video | 0.9656 | 0.9641 | 0.9640 | 0.9545 | 0.9389 |
| default | 0.9640 | 0.9621 | 0.9626 | 0.9533 | 0.9382 |

IoU on each frame after the cut (frame 12 is the new person's first)

| model | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video | 0.962 | 0.962 | 0.960 | 0.961 | 0.962 | 0.962 | 0.963 | 0.963 | 0.966 | 0.967 | 0.966 | 0.966 |
| default | 0.961 | 0.961 | 0.959 | 0.960 | 0.960 | 0.960 | 0.962 | 0.962 | 0.965 | 0.967 | 0.963 | 0.962 |

# EasyPortrait の連続、標本 1

| model | kind | frames | IoU | < 0.95 | the 4 frames after the cut |
| --- | --- | --- | --- | --- | --- |
| video | slow | 1200 | 0.9585 | 0.188 | - |
| video | fast | 1200 | 0.9543 | 0.229 | - |
| video | cut | 1200 | 0.9535 | 0.236 | 0.9515 |
| default | slow | 1200 | 0.9581 | 0.194 | - |
| default | fast | 1200 | 0.9542 | 0.243 | - |
| default | cut | 1200 | 0.9497 | 0.268 | 0.9483 |

IoU by motion, 1 - IoU of the ground truth with the previous frame's (cuts and first frames left out)

| model | 0-0.01 (663) | 0.01-0.02 (899) | 0.02-0.04 (836) | 0.04-0.08 (347) | 0.08-1 (655) |
| --- | --- | --- | --- | --- | --- |
| video | 0.9586 | 0.9576 | 0.9542 | 0.9562 | 0.9509 |
| default | 0.9568 | 0.9558 | 0.9518 | 0.9560 | 0.9510 |

IoU on each frame after the cut (frame 12 is the new person's first)

| model | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| video | 0.952 | 0.954 | 0.952 | 0.948 | 0.947 | 0.950 | 0.949 | 0.950 | 0.949 | 0.946 | 0.945 | 0.946 |
| default | 0.950 | 0.949 | 0.949 | 0.945 | 0.946 | 0.947 | 0.945 | 0.946 | 0.947 | 0.942 | 0.944 | 0.942 |

