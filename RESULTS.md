# Results

Cell format is (see evaluation script for details):
* First row = Similarity
* Second row = p-val (threshold we should aim: p<0.01)
* Third row = Ref p-vals (threshold we should aim: p>0.1)

| Who ran it    | Method                | CIFAR-10 (32x32)       | CelebA (64x64)        | COCO (128x128)           |
| :---          | :---                  | :----:                 | :----:                | :----:                   |
| joan          | Random                | <pre> 0.969 +- 0.007 / 0.973 +- 0.002 <br> 0.090764 <br> 0.000000 / 0.000000 </pre> | <pre> 0.938 +- 0.008 / 0.934 +- 0.004 <br> 0.767193 <br> 0.000000 / 0.000000 </pre> | <pre> 0.823 +- 0.031 / 0.848 +- 0.006 <br> 0.176156 <br> 0.000000 / 0.000000 </pre> |
| dipam          | Random               | <pre>  <br>  <br>  </pre> | <pre>  <br>  <br>  </pre> | <pre> <br> <br> </pre> |
| dipam          | CLIP                | <pre> 0.968 +- 0.008 / 0.971 +- 0.002 <br> 0.167698 <br> 0.000000 / 0.000000 </pre> | <pre> 0.954 +- 0.010 / 0.956 +- 0.004 <br> 0.260059 <br> 0.000000 / 0.000000 </pre> | <pre> 0.833 +- 0.025 / 0.852 +- 0.007 <br> 0.107291 <br> 0.000000 / 0.000000 </pre> |
| ...           | ...                   | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> | <pre> <br> <br> </pre> |
