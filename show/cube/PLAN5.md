# The rival is given the commands too. Frozen 2027-01-02, before any fresh scene is recorded, encoded or planned on
`RESULT4.md` left one question open: is the gain over the predictable subspace (2610.26979) only the use of the commands? Here both sides get the same
3 commanded directions, and differ only in what is added: our 4 slowest directions, or the k most predictable ones of the rival.
Development (videos 2 to 5, 20 starts per task, closed loop, percent within 4 cm at the last step): + 4 slow 56.0; + 4 predictable 37.0; + 8: 29.0; + 16: 23.0;
commanded only 20.0. Smaller k is better for the rival, so k = 2 is added now, untested, and the rival is scored by the better of k = 2 and k = 4
on the fresh scenes themselves. This favours the rival.
Scenes: new videos 24, 25 (examples), 26 to 29 (starts), never used; 60 starts x 5 tasks = 300; 20 pairs; planner, measure and authors' fitting data as in `PLAN4.md`.
Arms: true picture, commanded + 4 slow (ours), commanded + 2 predictable, commanded + 4 predictable.
Rules, last step, 95 percent paired bootstrap over scenes within task:
1. valid: true picture end >= 45 and ever >= 75.
2. ours - better rival >= 10 with the interval above 0. Passes: slow directions add something that predictable ones do not, on the cube. Fails: the paper cannot
   claim that its choice of coordinates is better than the published one; only the use of commands is left.
"Ever" and intervals by whole episode are reported and decide nothing. One environment, one seed for the rival's fit.

## Amendment, 2027-01-02, about 14:50 UTC, before any result was read
`fair.py final` also runs "commanded only", which the plan does not list, so there are 1,500 runs and not 1,200. `decide5.py` stopped on anything but four arms; it now expects these five by name. The extra arm is reported and decides nothing: both rules are unchanged. The run was stopped by a two-hour limit after 760 runs and resumed from there with the same commands.
