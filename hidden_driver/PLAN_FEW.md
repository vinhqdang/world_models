# How few randomly pushed carts are enough?

Written 2026-12-31, before any run. Follows `RESULT.md`: 12 random carts alone repair the effect of a push, mixed into
the log they do not. A method that joins a large confounded log with a tiny experiment is only worth making if, with
very few random carts, simple use of the data still fails.

New seeds 301 to 305, both shapes, strengths 0.5, 1, 1.5: 30 worlds. Random carts n = 1, 2, 3, 6 (the first n carts of
the same randomised world, so the sets are nested). Same score as before (`err_in`, three plans inside the range).

| arm | what it is |
|---|---|
| base | the log only |
| only_n | base network trained on the n random carts alone |
| ft_n | base, then 500 steps on the n random carts |
| bal_n | base network, half of every batch from the n random carts, half from the other 240 - n carts of the log |
| lin_n | least squares on the n random carts: movement on current push, 5 lags of movement, 5 lags of push, intercept |
| linres_n | least squares with the 5 lags of movement and push and the intercept taken from the log, and only the coefficient of the current push refitted on the n random carts |

## Rule
For each shape take the median over 15 worlds of each arm; the best simple arm at n is the lowest of those medians
over only, ft, bal, lin, linres. The direction stays open only if the best simple arm at **n = 2** is at least 0.5 in **both**
shapes. Otherwise it is dropped. Passing is not a result, only leave to look for a method.
