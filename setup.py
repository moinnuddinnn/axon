import sys
from pathlib import Path
from setuptools import setup, Extension

readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")

libs = [] if sys.platform == "win32" else ["m"]
threads = ["-pthread"] if sys.platform.startswith("linux") or sys.platform == "darwin" else []
setup(name="axon-nn", version="1.4.0.dev0", license="MIT", description="Train convolutional and dense neural networks on the CPU with Python and a C17 engine", python_requires=">=3.11",
      long_description=readme, long_description_content_type="text/markdown",
      keywords="neural networks, machine learning, convolution, continual learning, classification, regression, C17",
      project_urls={
          "Documentation": "https://github.com/moinnuddinnn/axon/blob/main/docs/API.md",
          "Issues": "https://github.com/moinnuddinnn/axon/issues",
          "Changelog": "https://github.com/moinnuddinnn/axon/blob/main/CHANGELOG.md",
      },
      url="https://github.com/moinnuddinnn/axon", py_modules=["axon", "_axon_data", "_axon_replay", "_axon_cnn", "_axon_checkpoint"],
      ext_modules=[Extension("ann", ["ann.c", "axon_core.c", "matrix.c", "tensor.c", "conv2d.c", "pool2d.c", "dense_bridge.c", "optimizer.c"], libraries=libs,
          define_macros=[("AXON_PTHREADS", "1")] if threads else [],
          extra_link_args=threads, extra_compile_args=["/std:c17"] if sys.platform=="win32" else ["-std=c17", *threads])])
