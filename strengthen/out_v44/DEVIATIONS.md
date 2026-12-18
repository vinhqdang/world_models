# Deviations (PREREG_v4_4 section 11)

Commit: 844860e7c45f20dc5642fefcceff41331cd77e54
EC arms: not_run
CPU differs from ENV_CPU.txt (logged, not refused): model name	: Intel(R) Xeon(R) Processor @ 2.30GHz
nproc: 1

Orchestration notes (operator):
1. A first start at this commit (d2cef6f) was stopped during step 1 (T0 tests) because the process was not detached from
   the controlling session; only the T0 log and empty folders existed; nothing was read; restarted from step 0.
2. A second start ran through W1, W1-population and W3-synthetic into GROT; the container was then restarted by the
   platform and all processes were killed. Its partial outputs were not used or analysed and were discarded.
3. The platform then replaced the container entirely (local disk lost). The local-only inputs were rebuilt with
   strengthen/scripts/restore_env.sh: the pinned packages (pip freeze identical to ENV_VERSIONS.txt), the same
   interpreter (hash identical, ENV_BUILD.txt identical), the upstream repository at the pinned commit, trait.csv
   re-downloaded from CyVerse, and the 24 GROT arrays regenerated from their fixed seeds. Every one of the 230
   manifest entries, including all 24 regenerated arrays, matched its frozen SHA-256 before this start, so the
   regeneration was bitwise identical and no amendment of the freeze was needed.
The final outputs are from this fourth start only, at the same frozen commit and seeds. Partial outputs are committed
periodically during the run as a safeguard against container loss; those commits add files outside the manifest only.
The "nproc: 1" in the CPU line reflects OMP_NUM_THREADS=1 set by the run script; the machine has 4 CPUs.
