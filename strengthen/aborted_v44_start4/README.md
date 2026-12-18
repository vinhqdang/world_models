# Aborted fourth start of the v4.4 confirmatory run

Started from commit 844860e (frozen inputs of d2cef6f; later commit adds files outside the manifest only) in a rebuilt container (see out_v44/DEVIATIONS.md, orchestration notes).
Steps 1-3 finished (T0, decision tests, W1 population and finite-n units, W3 synthetic, GROT). Step 4 (dm_control smoke)
stopped before any confirmatory dm_control unit ran: the rebuilt container lacked the system EGL library, so
`from dm_control import suite` raised `AttributeError: 'NoneType' object has no attribute 'eglQueryString'`
(out_v42/logs/dm_smoke.log). No result was inspected (the run script had written the step 2-3 summaries, which were not opened) and the decision code never ran; verdict.json was never written.

Fix: install libegl1, libegl-mesa0 and libgl1-mesa-dri (now step 2b of scripts/restore_env.sh). The run is restarted from
step 0 with empty output folders; these outputs are kept here only for the record and are not used.
