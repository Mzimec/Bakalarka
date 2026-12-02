# Dependencies

## Native engine on `main`

The Visual Studio 2022 build uses CMake 3.21+, a C++20 compiler and a Windows SDK.
The supplied `msvc-x64` preset selects Visual Studio 2022. The console
executable uses the native library produced by the same build. The rule
and encoder tables are checked into `Cards/native/generated`.
[Build and run commands](RUN_CONTROLS.md)

## Optional Python reference

The following Python dependencies apply to the `python` branch, its
development workflows and the optional reference checks. Its requirement
files define the dependencies for the engine, development and training.
[Reference checkout and test configuration](PROJECT_STRUCTURE.md#python-reference)

### Python Standard Library

```text
collections
dataclasses
enum
itertools
json
pathlib
secrets
shlex
time
traceback
typing
```

### Third-Party Python Packages

```text
immutabledict
cloudpickle
pytest
numpy
```

### External / Optional

```text
Ollama
```

`pytest` supports Python development and testing. NumPy is used for
training and reference inference. Ollama applies to the Python LLM
agent workflow.
