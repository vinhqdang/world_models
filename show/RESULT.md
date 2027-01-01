# Version 1 dropped before the test seeds, 2027-01-01

Independent review found that the ridge rival chose its penalty by an error summed over all outputs, most of which the
task does not ask for. Choosing it by the log determinant of the leave-one-out residual matrix, and weighting the cost by
the inverse of that matrix, gives (closed loop, 10 pairs, mean of 7 tasks, seeds 901 / 902):

| cost | average |
|---|---|
| picked form (version 1) | 86.6 / 89.7 |
| ridge as first coded, best of two | 55.4 / 57.1 |
| ridge with leave-one-out residual precision (`rival_logdet.py`) | 94.0 to 96.0 / 94.0 to 94.3 |

Rule 3 (20 points above the best rival) therefore fails. Picking a form adds nothing. What stays is the capability: a
frozen latent world model carries out start-dependent tasks given by a few before and after pairs, where a goal image or
a goal set gets 42 to 46. The simpler cost is the negative log density of the end given the start, learned from the pairs.
Also open: the PCA control used only 6 components and may be too weak.
