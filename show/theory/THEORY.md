# How many pairs does a start-dependent task need?
Coordinates of a picture: f in R^k. A task is a linear law from start x = f(before) to end y = f(after): y = Bx + b + e, with G = B - I.
Start x has mean m and covariance S; noise e has mean 0 and covariance Sig, independent of x. n pairs are shown, then a new start x.
Errors are squared and summed over the scored outputs (here the place of the cube in cm, a linear read of f). Write
s2 = tr Sig, spread = tr(B S B') (how much the right end moves with the start), dep = tr(G S G') (how much the wanted change depends on the start).

**1. A goal that ignores the start cannot do it, with any number of pairs.** If the target g depends on the pairs but not on x, then
E|g - y|^2 >= s2 + spread. Proof: x is independent of g, so E|Bx + b - g|^2 >= tr Cov(Bx). One goal image and every goal set are of this kind.
For the mean of the ends it is exactly (1 + 1/n)(s2 + spread).

**2. Copying a change leaves the start-dependence.** Mean change: exactly (1 + 1/n)(s2 + dep), since the error is G(xbar - x) + ebar - e.
Change of the nearest example J: exactly 2 s2 + E|G(x_J - x)|^2. With start density at most p and v the volume of the unit k-ball,
E|x_J - x|^2 >= k/(k+2) (n p v)^(-2/k), because P(|x_J - x| <= r | x) <= n p v r^k. So it falls no faster than n^(-2/k) when G has full
rank, and never below 2 s2.

**3. Regression.** Gaussian starts and least squares with intercept: for n > k + 2 exactly s2 (n+1)(n-2) / (n (n-k-2)); infinite for n = k + 2.
Proof: x - xbar has covariance (1 + 1/n) S and is independent of the scatter, which is Wishart with n - 1 degrees of freedom, so its inverse
has mean S^-1/(n-k-2). The start-dependence is gone, and dimension k sets the price.
*Crossover.* Least squares beats the mean change exactly when **n > k + 2 + k s2/dep**. If dep = 0 (a pure shift) it never does.

**4. No method escapes the price of k.** One output. Draw the task with G S^(1/2) isotropic Gaussian of total size dep, and a flat prior on b.
Averaged over tasks, every method has error at least (1 + 1/n)(s2 + k / ((n-1)/s2 + k/dep)), and also at least
(1 + 1/n)(s2 + dep (1 - (n-1)/k)) for n <= k, with equality as s2 -> 0. Ridge with penalty s2 k/dep (toward no change) attains the exact
optimum. Proof: the posterior variance is (x-xbar)'(W/s2 + k I/dep)^-1 (x-xbar) in whitened coordinates; use convexity of the matrix inverse
with E W = (n-1) I, or keep only the null space of W, of dimension k - n + 1. An average bounds the worst task from below.
So with fewer pairs than coordinates a share 1 - (n-1)/k of the start-dependence stays unlearned. This is why 192 latent numbers do not work
with 20 pairs and 7 coordinates do.

**5. From target to outcome.** The plan ends at z, the model predicted z^. With read R and read errors r, |place(z) - place wanted| <=
|R(f(z) - f(z^))| (model) + |R(f(z^) - g)| (planner) + |R(g - y)| (items 1 to 4) + r (coordinates that do not show the place).
The last term is the cost of keeping too few coordinates; item 3 is the cost of keeping too many.

Status of the parts: the risk of least squares, the curse of nearest neighbours and the Bayes property of ridge are textbook facts. What is
ours is the setting, the split into spread and dep, the crossover, and the test below. Limits: linear law, Gaussian starts in 3, one output
or equal noise in 4. Real starts lie near a surface of lower dimension than k, so nearest change does better than item 2 with k = 7.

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
For the three shifts the mean change has the smaller or equal error at almost every n, as item 3 says it should; the gain of pairs is in the two tasks that depend on
the start: at 20 pairs 2.4 against 113.9 (middle line) and 7.8 against 128.4 (mirror).
Not tested: the role of k itself. Only k = 7 was measured; the claim about 192 numbers rests on item 4.
