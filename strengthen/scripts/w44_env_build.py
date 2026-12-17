"""Prints the BLAS / LAPACK build of numpy and scipy (numpy.show_config, scipy.show_config) and the interpreter binary
(review round 4, N-8). Recorded before the freeze in strengthen/out_v44_prefreeze/ENV_BUILD.txt; w44_run_all.sh regenerates
it and refuses on any difference. The CPU model is recorded separately (ENV_CPU.txt); a different CPU is logged, not refused."""
import contextlib
import hashlib
import io
import os
import sys

import numpy
import scipy

print("# BLAS / LAPACK build of numpy and scipy (numpy.show_config, scipy.show_config) and the interpreter binary")
exe = os.path.realpath(sys.executable)
print("python_executable:", exe)
print("python_executable_sha256:", hashlib.sha256(open(exe, "rb").read()).hexdigest())
for m in (numpy, scipy):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        m.show_config()
    print(f"== {m.__name__} {m.__version__}")
    print(b.getvalue().rstrip())
