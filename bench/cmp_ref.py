import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
print("identical to reference:", all(np.array_equal(a[k], b[k]) for k in a.files))
