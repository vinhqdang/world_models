# Deviations (PREREG_v4_4 section 11)

Commit: c595767cc834a0e256c7404648690fc6039ed9de
EC arms: not_run
CPU differs from ENV_CPU.txt (logged, not refused): model name	: Intel(R) Xeon(R) Processor @ 2.30GHz
nproc: 1

Orchestration notes (operator):
The frozen commit is d2cef6f. This run starts from c595767, a later pushed commit on main that differs from d2cef6f
only by files outside FREEZE_MANIFEST_v4_4 (paper drafts, restore_env.sh, the archive below); the manifest check passed.
1. A first start was stopped during step 1 (T0 tests) because the process was not detached; nothing was read.
2. A second start reached GROT; the container was restarted by the platform and all processes were killed. Its partial
   outputs were not used or analysed and were discarded.
3. The platform then replaced the container (local disk lost). Local-only inputs were rebuilt with
   strengthen/scripts/restore_env.sh; pip freeze, interpreter hash and BLAS build were identical to the frozen records,
   and all 230 manifest entries (including the 24 regenerated GROT arrays) matched their frozen SHA-256.
4. A fourth start (from 844860e) completed steps 1-3 and stopped at the step 4 dm_control smoke: the rebuilt container
   lacked the system EGL library, so dm_control could not be imported. No confirmatory dm_control unit ran, no
   analysis output was read, and verdict.json was never written. Its outputs are archived, unused, in
   strengthen/aborted_v44_start4/. The EGL libraries (libegl1, libegl-mesa0, libgl1-mesa-dri) were installed
   (now step 2b of restore_env.sh), and this fifth start reruns everything from step 0 with empty output folders.
The final outputs are from this fifth start only, at the same frozen inputs and seeds. Partial outputs are committed
periodically as a safeguard against container loss; those commits add files outside the manifest only.
The "nproc: 1" in the CPU line reflects OMP_NUM_THREADS=1 set by the run script; the machine has 4 CPUs.

Erratum to the orchestration notes above (operator, added after the run): the starts are numbered as follows.
Start 1 stopped during T0 (not detached). Start 2 was killed by a platform container restart during GROT. Start 3 was
launched at d2cef6f in the same container after start 2's outputs were moved out, and was killed when the platform replaced
the container (note 3); its outputs were lost with the local disk and were never inspected. Start 4 (from 844860e, after
the rebuild) stopped at the dm_control smoke (note 4). Start 5 (from c595767) produced every output in this folder.
