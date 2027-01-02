# Contributing to AXON

Create a branch from main. Use a clean virtual environment with CPython, matching
development headers and a C17 compiler. Run these commands from the checkout.

```sh
python -m pip install .
python -m unittest -v test_axon
python test.py
python -I test_installed.py
cc -std=c17 -Wall -Wextra -Werror test_gradients.c axon_core.c optimizer.c matrix.c -lm -o gradients
./gradients
cc -std=c17 -Wall -Wextra -Werror tensor.c test_tensor.c -o /tmp/axon-tensor && /tmp/axon-tensor
cc -std=c17 -Wall -Wextra -Werror tensor.c conv2d.c test_conv2d.c -o /tmp/conv && /tmp/conv
cc -std=c17 -Wall -Wextra -Werror tensor.c pool2d.c test_pool2d.c -lm -o /tmp/pool && /tmp/pool
cc -std=c17 -O2 -Wall -Wextra -Werror axon_core.c matrix.c optimizer.c tensor.c conv2d.c pool2d.c dense_bridge.c test_bridge.c -lm -o /tmp/bridge && /tmp/bridge
```

Reinstall after C changes. Add a regression test for bug fixes. For numerical
changes include the gradient check and compare portable and optimized paths.
Keep benchmark dependencies out of runtime code. Explain API changes in
docs/API.md and include reproduction steps in your pull request.
