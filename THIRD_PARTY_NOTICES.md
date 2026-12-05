# Third-party notices

Atlas distributions may bundle or invoke the following components. Each
component remains under its own license; the versions actually shipped are
recorded in the package manifest and the bundled Python environment.

| Component | License | Notes |
| --- | --- | --- |
| CPython | PSF License 2.0 | Bundled when the package includes a Python home |
| NumPy | BSD-3-Clause | Core numerical dependency |
| PyTorch | BSD-3-Clause | Optional model backend |
| Transformers | Apache-2.0 | Optional model backend |
| safetensors | Apache-2.0 | Weight loading |
| SciPy | BSD-3-Clause | Optional statistics backend |
| PEFT | Apache-2.0 | Optional adapter backend |
| jsonschema | MIT | Contract validation |
| Microsoft Visual C++ Redistributable | Microsoft Visual Studio license terms | Bundled beside the Windows Python runtime |
| llama.cpp / GGUF loaders | MIT or component-specific | Caller-supplied executable or library |
| ONNX Runtime | MIT | Caller-supplied optional backend |
| SymPy / mpmath | BSD-3-Clause | Caller-supplied optional symbolic backend |
| pyarrow | Apache-2.0 | Caller-supplied optional parquet backend |
| Triton | MIT | Caller-supplied optional Linux backend |
| rug / GMP / MPFR | LGPL-3.0+ (rug); GMP LGPL-3.0+ or GPL-2.0+; MPFR LGPL-3.0+ | Native directed-rounding interval kernel; linked or bundled according to the build |

This file records the components known to the packager. It is not a
replacement for the license files shipped by each upstream project. When
redistributing a package, include the upstream notices and license texts
that apply to the exact versions in that package.