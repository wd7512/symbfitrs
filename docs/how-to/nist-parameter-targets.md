# NIST parameter targets

MGH17, Lanczos, and Gauss models have pairs or triples of interchangeable terms.
The certified parameters pick one ordering, so the gate's workload
(`bench/gate/workload.py`) accepts every equivalent ordering and uses the smallest
scaled parameter error. The loss target and allowed parameter error are the same for
both builds.

For MGH17 start 1, both orders give a loss near `1.6560286962e-6`. The verified
SVD candidate recovered the swapped exponential pairs with scaled parameter
error `9.33e-12` against the equivalent certified order.
