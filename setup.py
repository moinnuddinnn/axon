import sys
from setuptools import setup, Extension

libs = [] if sys.platform == "win32" else ["m"]
setup(name="ann", version="0.1.0",
      ext_modules=[Extension("ann", ["ann.c"], libraries=libs)])
