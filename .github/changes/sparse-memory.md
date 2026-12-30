Large sparse fits no longer reserve or fill a full Jacobian's worth of memory before fitting: a 2,000-parameter spline on 128,000 points drops from 13.6 GB to under 100 MB.
