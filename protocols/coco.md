| model | frozen params | trained params | mAP50 | mAP50-95 | ms/image |
|---|---|---|---|---|---|
| yolo26n | 0 | 2,572,280 | 55.0 | 39.5 | 4.3 |
| yolo26s | 0 | 10,009,784 | 63.2 | 47.0 | 4.2 |
| analog-relations (24 epochs) | 0 | 20,721 | 0.0 | 0.0 | 5.7 |
| analog-dinov2 (12 epochs) | 23,103,360 | 69,845 | 15.7 | 4.7 | 16.3 |
| analog-dinov2 (12 epochs, width 256, 8 prototypes) | 23,103,360 | 451,077 | 16.9 | 5.4 | 19.9 |
| yolo26s-scratch | 0 | 10,009,784 | 36.5 | 24.2 | 4.2 |
