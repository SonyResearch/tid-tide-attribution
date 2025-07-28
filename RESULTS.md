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
| dipam          | Random               | <pre>  <br>  <br>  </pre> | <pre>  <br>  <br>  </pre> | <pre> <br> <br> </pre> |
| dipam          | CLIP                | <pre> 0.968 +- 0.008 / 0.971 +- 0.002 <br> 0.167698 <br> 0.000000 / 0.000000 </pre> | <pre> 0.954 +- 0.010 / 0.956 +- 0.004 <br> 0.260059 <br> 0.000000 / 0.000000 </pre> | <pre> 0.833 +- 0.025 / 0.852 +- 0.007 <br> 0.107291 <br> 0.000000 / 0.000000 </pre> |
| ...           | ...                   | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> |
