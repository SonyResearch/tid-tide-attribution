# Results

Cell format is (see evaluation script for details):
* First row = Pixel Cosine Similarities - (lower/stable better)
* Second row = Hit ratio when Pixel Cosine Similarities < T (number of samples with significant changes) - (higher/lower better)

Results with K = 100 (CIFAR), 300 (CelebA), and 200 (COCO).

| Who ran it    | Method              | CIFAR-10 (32x32)       | CelebA (64x64)        | COCO (128x128)           |
| :---          | :---                | :----:                 | :----:                | :----:                   |
| dipam          | Random             | <pre> 0.958 +- 0.006 / 0.960 +- 0.002 <br> T=0.9 -> 0.070 (7.0) / 0.041 (37.0) </pre> | <pre> 0.976 +- 0.005 / 0.969 +- 0.002 <br> T=0.9 -> 0.030 (3.0) / 0.061 (55.0) </pre> | <pre> 0.843 +- 0.014 / 0.860 +- 0.006 <br> T=0.7 -> 0.100 (10.0) / 0.056 (50.0) </pre> |
| dipam          | Pixel-Cosine       | <pre> 0.962 +- 0.006 / 0.967 +- 0.002 <br> T=0.9 -> 0.060 (6.0) / 0.030 (27.0) </pre> | <pre> 0.964 +- 0.005 / 0.968 +- 0.003 <br> T=0.9 -> 0.040 (4.0) / 0.063 (57.0) </pre> | <pre> 0.842 +- 0.027 / 0.859 +- 0.006 <br> T=0.7 -> 0.060 (6.0) / 0.050 (45.0) </pre> |
| dipam          | CLIP               | <pre> 0.963 +- 0.007 / 0.971 +- 0.002 <br> T=0.9 -> 0.060 (6.0) / 0.031 (28.0) </pre> | <pre> 0.960 +- 0.005 / 0.959 +- 0.004 <br> T=0.9 -> 0.070 (7.0) / 0.084 (76.0) </pre> | <pre> 0.809 +- 0.017 / 0.824 +- 0.009 <br> T=0.7 -> 0.130 (13.0) / 0.114 (103.0) </pre> |
| dipam          | Unlearning         | <pre> 0.971 +- 0.005 / 0.972 +- 0.002 <br> T=0.9 -> 0.020 (2.0) / 0.031 (28.0) </pre> | <pre> 0.968 +- 0.005 / 0.970 +- 0.003 <br> T=0.9 -> 0.050 (5.0) / 0.052 (47.0) </pre> | <pre> 0.857 +- 0.012 / 0.863 +- 0.006 <br> T=0.7 ->  </pre> |
| dipam          | DTRAK              | <pre> 0.964 +- 0.005 / 0.968 +- 0.002 <br> T=0.9 -> 0.030 (3.0) / 0.042 (38.0) </pre> | <pre> 0.968 +- 0.005 / 0.969 +- 0.003 <br> T=0.9 -> 0.080 (8.0) / 0.057 (51.0) </pre> | <pre> 0.835 +- 0.018 / 0.865 +- 0.005 <br> T=0.7 -> 0.120 (12.0) / 0.051 (46.0) </pre> |
| dipam          | Classifier (ours)  | <pre> 0.969 +- 0.007 / 0.974 +- 0.002 <br> T=0.9 -> 0.020 (2.0) / 0.024 (22.0) </pre> | <pre> 0.963 +- 0.008 / 0.964 +- 0.003 <br> T=0.9 -> 0.070 (7.0) / 0.067 (60.0) </pre> | <pre>  <br>  </pre> |
