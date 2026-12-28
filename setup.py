import sys
from setuptools import setup, Extension

libs = [] if sys.platform == "win32" else ["m"]
setup(name="axon-nn", version="1.0.0rc1", license="MIT", description="Dense neural networks in C with a Python interface", python_requires=">=3.11",
      long_description=open("README.md", encoding="utf-8").read(), long_description_content_type="text/markdown",
      url="https://github.com/moinnuddinnn/axon", py_modules=["axon", "_axon_data"],
      ext_modules=[Extension("ann", ["ann.c", "axon_core.c", "matrix.c", "optimizer.c"], libraries=libs, extra_compile_args=["/std:c17"] if sys.platform=="win32" else ["-std=c17"])])
