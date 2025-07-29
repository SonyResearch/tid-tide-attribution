# Results

Results with K = 100 (CIFAR), 300 (CelebA), and 200 (COCO).

Cell format is (see evaluation script for details):
* First row = Similarities (lower/stable better)
* Second row = Similarity ratio (lower better)
* Third row = Ref p-vals (higher/higher better)
* Fourth row = MSE (higher/higher better)

| Who ran it    | Method                | CIFAR-10 (32x32)       | CelebA (64x64)        | COCO (128x128)           |
| :---          | :---                  | :----:                 | :----:                | :----:                   |
| joan          | Random                | <pre>  <br>  <br>  <br>  </pre> | <pre>  <br>  <br>  <br>  </pre> | <pre>  <br>  <br>  <br>  </pre> |
| joan          | Pixel-Cosine          | <pre>  <br>  <br>  <br>  </pre> | <pre>  <br>  <br>  <br>  </pre> | <pre>  <br>  <br>  <br>  </pre> |
| dipam          | Random               | <pre>  <br>  <br>  <br>  </pre> | <pre>  <br>  <br>  </pre> | <pre> <br> <br> </pre> |
| dipam          | CLIP                | <pre> 0.963 +- 0.007 / 0.971 +- 0.002 (ref similarity = 0.034) <br> 0.008 +- 0.008 <br> 0.000000 <br> 1.83e-02 +- 4.39e-03 / 1.56e-02 +- 1.32e-03 </pre> | <pre> <br>  <br> <br> </pre> | <pre>  <br>  <br> <br> </pre> |
| ...           | ...                   | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> |
