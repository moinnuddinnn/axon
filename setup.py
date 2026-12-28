import sys
from setuptools import setup, Extension

libs = [] if sys.platform == "win32" else ["m"]
setup(name="axon-nn", version="0.6.0", py_modules=["axon"],
      ext_modules=[Extension("ann", ["ann.c", "axon_core.c", "matrix.c", "optimizer.c"], libraries=libs)])
