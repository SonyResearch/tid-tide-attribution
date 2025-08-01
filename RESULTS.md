# Results

Results with K = 100 (CIFAR), 300 (CelebA), and 200 (COCO).

Cell format is (see evaluation script for details):
* First row = Similarities (lower/stable better)
* Second row = Similarity ratio (lower better)
* Third row = Ref p-vals (higher/higher better)
* Fourth row = MSE (higher/higher better)

| Who ran it    | Method                | CIFAR-10 (32x32)       | CelebA (64x64)        | COCO (128x128)           |
| :---          | :---                  | :----:                 | :----:                | :----:                   |
| joan          | Random                | <pre> 0.968 +- 0.006 / 0.970 +- 0.002 <br> 0.002 +- 0.007 <br> 4.13e-34 <br> 1.58e-02 +- 3.43e-03 / 1.52e-02 +- 1.15e-03 </pre> | <pre> 0.965 +- 0.005 / 0.967 +- 0.003 <br> 0.002 +- 0.007 <br> 2.97e-99 <br> 2.21e-02 +- 2.79e-03 / 2.00e-02 +- 1.70e-03 </pre> | <pre> 0.829 +- 0.019 / 0.849 +- 0.007 <br> 0.021 +- 0.021 <br> 2.79e-65 <br> 1.22e-01 +- 1.13e-02 / 1.10e-01 +- 5.24e-03 </pre> |
| joan          | Pixel-Cosine          | <pre> 0.965 +- 0.007 / 0.970 +- 0.002 <br> 0.006 +- 0.007 <br> 4.15e-34 <br> 1.89e-02 +- 4.51e-03 / 1.53e-02 +- 9.80e-04 </pre> | <pre> 0.966 +- 0.004 / 0.968 +- 0.003 <br> 0.002 +- 0.006 <br> 2.84e-99 <br> 2.13e-02 +- 2.62e-03 / 1.92e-02 +- 1.67e-03 </pre> | <pre>  <br>  <br>  <br>  </pre> |
| dipam          | Random               | <pre> 0.958 +- 0.006 / 0.960 +- 0.002 <br> 0.003 +- 0.007 <br> 4.13e-34 <br> 2.04e-02 +- 3.63e-03 / 1.99e-02 +- 1.13e-03 </pre> | <pre> 0.972 +- 0.004 / 0.967 +- 0.003 <br> -0.006 +- 0.006 <br> 2.72e-99 <br> 1.76e-02 +- 2.23e-03 / 1.95e-02 +- 1.88e-03 </pre> | <pre> <br> <br> </pre> |
| dipam          | Pixel-Cosine        | <pre> 0.962 +- 0.006 / 0.967 +- 0.002 <br> 0.005 +- 0.007 <br> 4.13e-34 <br> 1.94e-02 +- 4.47e-03 / 1.68e-02 +- 1.30e-03 </pre> | <pre> 0.964 +- 0.005 / 0.968 +- 0.003 <br> 0.005 +- 0.007 <br> 3.45e-99 <br> 2.27e-02 +- 3.06e-03 / 1.92e-02 +- 1.70e-03 </pre> | <pre> 0.843 +- 0.017 / 0.861 +- 0.006 <br> 0.018 +- 0.018 <br> 2.19e-65 <br> 1.13e-01 +- 9.44e-03 / 1.06e-01 +- 5.23e-03 </pre> |
| dipam          | CLIP                | <pre> 0.963 +- 0.007 / 0.971 +- 0.002 <br> 0.008 +- 0.008 <br> 4.14e-34 <br> 1.83e-02 +- 4.39e-03 / 1.56e-02 +- 1.32e-03 </pre> | <pre> 0.960 +- 0.005 / 0.959 +- 0.004 <br> -0.001 +- 0.008 <br> 3.63e-99 <br> 2.54e-02 +- 2.85e-03 / 2.54e-02 +- 2.35e-03 </pre> | <pre> 0.809 +- 0.017 / 0.824 +- 0.009 <br> 0.015 +- 0.020 <br> 2.00e-65 <br> 1.38e-01 +- 1.10e-02 / 1.29e-01 +- 6.24e-03 </pre> |
| ...           | ...                   | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> |
