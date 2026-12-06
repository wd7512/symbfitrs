# NIST parameter targets

MGH17, Lanczos, and Gauss models have pairs or triples of interchangeable terms.
The certified parameters pick one ordering. The paired gate measures parameter
recovery against every equivalent ordering and uses the smallest scaled error.
The loss target and allowed parameter error stay fixed for both builds.

For MGH17 start 1, both orders give a loss near `1.6560286962e-6`. The verified
SVD candidate recovered the swapped exponential pairs with scaled parameter
error `9.33e-12` against the equivalent certified order.
