# How many pairs does a start-dependent task need?
Coordinates of a picture: f in R^k. A task is a linear law from start x = f(before) to end y = f(after): y = Bx + b + e, with G = B - I.
Start x has mean m and covariance S; noise e has mean 0 and covariance Sig, independent of x. n pairs are shown, then a new start x.
Errors are squared and summed over the scored outputs (here the place of the cube in cm, a linear read of f). Write
s2 = tr Sig, spread = tr(B S B') (how much the right end moves with the start), dep = tr(G S G') (how much the wanted change depends on the start).

**1. A goal that ignores the start cannot do it, with any number of pairs.** The new start is independent of the pairs. If the target g depends on the pairs but not on x, then
E|g - y|^2 >= s2 + spread. Proof: x is independent of g, so E|Bx + b - g|^2 >= tr Cov(Bx). One goal image is of this kind, and so is a goal set
summarised without looking at x (a mean, a density). A set whose member is picked or weighted by x is not.
For the mean of the ends it is exactly (1 + 1/n)(s2 + spread).

**2. Copying a change leaves the start-dependence.** Mean change: exactly (1 + 1/n)(s2 + dep), since the error is G(xbar - x) + ebar - e.
Change of the nearest example J: exactly 2 s2 + E|G(x_J - x)|^2. With start density at most p and v the volume of the unit k-ball,
E|x_J - x|^2 >= k/(k+2) (n p v)^(-2/k), because P(|x_J - x| <= r | x) <= n p v r^k. So with isotropic Gaussian starts,
where E|G d|^2 = tr(G'G) E|d|^2 / k, or when G has full column rank, the excess over 2 s2 falls no faster than n^(-2/k). In no case is the
error below 2 s2.

**3. Regression.** Gaussian starts and least squares with intercept: for n > k + 2 exactly s2 (n+1)(n-2) / (n (n-k-2)); infinite for n = k + 2.
Proof: x - xbar has covariance (1 + 1/n) S and is independent of the scatter, which is Wishart with n - 1 degrees of freedom, so its inverse
has mean S^-1/(n-k-2). The start-dependence is gone, and dimension k sets the price.
*Crossover.* Least squares beats the mean change exactly when **n > k + 2 + k s2/dep**. If dep = 0 (a pure shift) it never does.

**4. No method escapes the price of k.** One output, Gaussian starts, Gaussian noise, error taken in the worst case over b (limit of wide priors).
(a) *Fewer pairs than coordinates.* For n <= k and every method there is a task of start-dependence dep with error at least
(1 + 1/n)(s2 + dep (1 - (n-1)/k)). Proof: draw the direction of G S^(1/2) uniformly with fixed size. The pairs show G only on the row space of the
centred starts, of dimension n - 1; on the rest, of dimension k - n + 1, its sign is free. The noise need not be Gaussian for this part's dep term.
(b) *Any n, averaged over tasks* with G S^(1/2) isotropic Gaussian and E size dep: at least (1 + 1/n)(s2 + k / ((n-1)/s2 + k/dep)). This is a bound on
the average over that family, not for every task of size exactly dep. Proof: the posterior variance is (x-xbar)'(W/s2 + k I/dep)^-1 (x-xbar) in whitened
coordinates; convexity of the inverse, E W = (n-1) I. The exact optimum is ridge toward no change with a free intercept and penalty
(s2 k/dep) tr(G S G'), which needs S, s2 and dep. As s2 -> 0 it meets (a). Several outputs: the same if Sig is a multiple of I and the priors are
independent and equal.
The bounds are for tasks that may point in any of the k directions. They would explain why 20 pairs fail in 192 numbers if the task can use all of
them; a method that knows a structure (few directions, sparsity) is not bound by 192. Finding such a structure without labels is what the coordinates do.

**5. From target to outcome.** The plan ends at z, the model predicted z^. With read R and read errors r, |place(z) - place wanted| <=
|R(f(z) - f(z^))| (model) + |R(f(z^) - g)| (planner) + |R(g - y)| (items 1 to 4) + |r(z)| + |r(wanted)|
(coordinates that do not show the place). Items 1 to 4 give mean squares, so the third term is at most their square root on average.
The last term is the cost of keeping too few coordinates; item 3 is the cost of keeping too many.

Status of the parts: the risk of least squares, the curse of nearest neighbours and the Bayes property of ridge are textbook facts. What is
ours is the setting, the split into spread and dep, the crossover, and the test below. Limits: linear law, Gaussian starts in 3, and in 4,
one output or equal noise in 4. Real starts lie near a surface of lower dimension than k, so nearest change does better than item 2 with k = 7.

# Test, frozen before the errors on the fresh scenes are computed (2027-01-01)
`real.py`: s2, dep, S, B are measured on the 80 development pairs of each task. Nothing is fitted to an error. They predict the squared error
of pairs, mean change, nearest change and goal set at n = 5, 7, 10, 15, 20, 30, 40 on the fresh scenes: 140 numbers. For `pairs` the prediction
is the method run on Gaussian data with these parameters. Success rates on these scenes are already known; these errors are not.
On development scenes: median |log ratio| 0.05, 86 percent within 25 percent, nearest change predicted up to 2.3 times too large at n = 40.
Holds if: (a) median |log ratio| <= log 1.25; (b) at least 80 percent within a factor 1.5; (c) where the predicted errors of pairs and mean change
differ by more than 25 percent, the better one is called right in at least 90 percent of the cases.

# Result, fresh scenes, run once: all three hold (`final.txt`)
(a) median |log ratio| 0.136 (bar 0.223). (b) 95.7 percent within a factor 1.5 (bar 80); 72 percent within 25 percent. (c) 26 of 26.
By arm, median |log ratio|: pairs 0.17, mean change 0.14, nearest change 0.10, goal set 0.05. The errors are mostly a little larger than
predicted for pairs: the fresh scenes are a slightly different draw. Largest miss: nearest change, middle line, n = 40, 47.4 against 17.8.
For the three shifts the mean change has the smaller or equal error at almost every n, as item 3 says for least squares; the gain of pairs is in the two tasks that depend on
the start: at 20 pairs 2.4 against 113.9 (middle line) and 7.8 against 128.4 (mirror).

**This test was too easy** (found by an independent check afterwards). A formula without n (2 s2, s2 + dep, 2 s2 + dep, s2 + spread) has median 0.190 and
81 percent within 1.5, so it also meets (a) and (b); the rule "pairs win if dep > s2" meets (c). Errors measured on development scenes at the same n
predict better than the theory (0.123). So it shows consistency, not that the theory gets n or k right. `vary.py` is the harder test.

# Harder test: both k and n change. Frozen before these errors are computed on the fresh scenes (2027-01-01)
`vary.py`: k = 3, 5, 7, 11, 19, 35 (3 commanded directions and the slowest), n = 6, 10, 20, 40, five tasks, 120 numbers; error against the true place,
so reading errors count. Parameters from development scenes only. Holds if (a) median |log ratio| <= log 1.35 and at most 0.7 of the best of
three simple guesses (one number per task; the noise floor at each k; the theory at k = 7 for every k); (b) correlation of logs over n and k, after the
mean of each task is removed, >= 0.8; (c) the k with the smallest predicted error gives a measured error within 1.2 of the best k (geometric mean).
Development scenes: (a) 0.117 against 0.429; (b) 0.965; (c) 1.12. The first form of (c), within 0.05 of the best fixed k known afterwards, failed there
(1.12 against 1.04 for k = 3) and was replaced before the fresh run. These scenes were used before for success rates and for k = 7.

Result, run once: all three hold (`vary_final.txt`). (a) 0.226 (bar 0.300), best simple guess 0.454, ratio 0.50. (b) 0.970. (c) 1.13.
Measured errors run from 1.4 to 155. Misses: for more than 11 coordinates the error is mostly larger than predicted, up to 4 times (up 8 cm, k = 35, n = 10).
Seen here, not a claim: keeping only the 3 commanded directions is best or near best at every n (1.06 of the best, k = 7: 1.58), yet in ideal
search on development scenes 3 directions did worse than 7 (56.9 against 74.1 percent at 20 pairs). This measure counts one reading error, a chosen picture two (item 5).
Which is better in closed loop is open. Also open: that the first three commands are the useful ones was chosen by hand.

# Sources for the known parts (checked 2027-01-01; "seen" = statement confirmed at the source)
- Least squares under Gaussian random design (item 3): Stein 1960, "Multiple regression", in Olkin (ed.), Contributions to Probability and Statistics, 424-443;
  Breiman and Freedman 1983, JASA 78:131-136; Rosset and Tibshirani, arXiv 1704.08160, Theorem 2 and Corollary 2 (seen). Our expression with an intercept is the total
  risk; it was not found written in this form, and follows from the mean of the inverse Wishart.
- Nearest neighbour (item 2): Cover 1968, IEEE Trans. Inf. Theory 14:50-55 (risk at most twice the Bayes risk in the limit); the identity 2 s2 + E|G d|^2 is direct and holds
  for one neighbour only. Distance rate: Biau and Devroye 2015, Lectures on the Nearest Neighbor Method, Theorems 2.1 and 2.3 (seen). These are upper bounds for bounded
  starts; our lower bound is the small-ball argument in item 2.
- Fewer pairs than coordinates (item 4): Mourtada 2022, Annals of Statistics, arXiv 1912.10754, Proposition 1 (minimax excess risk infinite for n < d) and the Bayes ridge
  risk in its proof (seen); Hastie, Montanari, Rosset, Tibshirani 2022, arXiv 1903.08560, Lemma 1. Item 4 is these facts with a prior of fixed size, an intercept and a new start.
- Slow features: Wiskott and Sejnowski 2002, Neural Computation 14:715-770. Canonical correlation: Hotelling 1936, Biometrika 28:321-377.
- To cite against us: arXiv 2612.39633 finds that the response of the LeWM latent to actions needs 4.5 to 18 directions at one state and 66 to 93 pooled. So a few
  global commanded directions do not span what the actions can change; we claim only that they are predictable from the command and enough for these tasks.
- Nearest published methods to compare with: slow directions as planning cost (2611.40497) and a predictable linear subspace as cost (2610.26979), both on frozen LeWM.
