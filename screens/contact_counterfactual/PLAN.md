# Headroom of one-event counterfactuals under contact (frozen before results). Simulation screen, no learning.
MuJoCo planar T-block + force-limited pusher, one 0.3 s transition, start states near contact.
Hidden disturbance eps (one per event, same under both actions):
 D1 offset added to pusher target; D2 constant external force on block; D3 hidden friction/damping scale of block.
Observe y = F(s,a,eps) (block pose + pusher position). Predict block pose under another action a'.
Methods (all given the TRUE simulator, so learning error is zero):
 mean      E_eps F(s,a',eps)
 reuse     y + E F(s,a') - E F(s,a)              (2611.24778)
 matched   find delta: F(s,a+delta,0) ~ y; predict F(s,a'+delta,0)
 posterior E[F(s,a',eps) | y], observation noise 1 mm: best possible
Error: RMSE over block x, y and 5 cm * angle, on events where the block is touched under a or a'.
headroom = 1 - RMSE(posterior)/min(RMSE of the three simple methods)
STOP unless headroom >= 30% in at least 2 of 3 disturbance types (point estimate; bootstrap CI over states reported).
Gates: posterior at a'=a reproduces y (RMSE < 1.5 mm); reuse exact at a'=a; contact events >= 200 per type.
