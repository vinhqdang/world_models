# Reacher: development notes, 2027-01-02 (no fresh scenes, no frozen rule yet)
Checks before anything was planned:
- Our simulation repeats the authors' motion exactly (each command is applied twice).
- Our frames differ from theirs by a faint fixed shading (2.6 grey levels of 255, graphics card against software). It moved the latent by 0.24 of a variance near 1
  and raised the model's one-step error from 0.17 to 0.37 of the change. One fixed picture added to our frames brings the latent gap to 0.0005 (`shade.py`).
- The same check on the other worlds: cube 0.0001, two-room 0.0 (frames identical). So earlier results are not touched, and the two-room world
  missed its validity rule for other reasons.
First closed loop, 12 starts per task, 5 tasks, 20 pairs, percent with elbow and tip within 3 cm at the last step / at any step (`dev2/`):
true picture 70.0 / 95.0; slow 4: 51.7 / 85.0; slow 6: 55.0 / 93.3; slow 8: 63.3 / 93.3; slow 12: 46.7 / 85.0; nearest change in slow 8: 60.0 / 85.0;
full latent 15.0 / 46.7; main 8 directions 10.0 / 28.3.
Reading, 60 scenes only: a usable second world; few slow directions are needed for it to work at all; fitting a map is not shown better than copying
the nearest change here (3 points). The command finds at most one direction (0.56, then 0.001), as the same push moves the picture differently at each angle.

Error of the predicted end, no planning (`when.py`, `when.txt`, 100 other development scenes per task): with 20 pairs in slow 8 the squared error of the fitted map is
0.26 times that of the nearest change (geometric mean over tasks), lower in all five tasks. So the near tie in closed loop (60 scenes, 3 points) is either
chance or the error of execution hiding the better target; a larger closed-loop run must tell. In slow 4 the gain is smaller (0.67) and gone at 40 pairs.
