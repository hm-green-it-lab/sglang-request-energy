# Install the attribution SDK

This feature branch extends Bene's `resource-tracking` baseline
`90c8d408466081a030f1f37ace8021182f66d5c3`, including overlap commit
`dd2f70faa9740f27a1f0d848031a2b00e96ca839`, on SGLang v0.5.21.
His `step_trace_client.py` and `plot_step_trace.py` are unchanged.

The engine adapter imports `request_energy` from the independent
[SDK repository](https://github.com/hm-green-it-lab/inference-energy-attributor/tree/codex/request-energy-sdk).
Install **llm-request-energy 0.2.1** into the engine's Python environment.
The pure Python SDK wheel is not the compiled SGLang engine. It has no NVML,
Java or automation dependency. Only the host collector needs optional readers.

```bash
git clone --branch v0.2.1 git@github.com:hm-green-it-lab/inference-energy-attributor.git
cd inference-energy-attributor
sha256sum -c artifacts/SHA256SUMS
uv pip install --python /absolute/path/to/engine-venv/bin/python \
  artifacts/llm_request_energy-0.2.1-py3-none-any.whl
/absolute/path/to/engine-venv/bin/python -c \
  'import request_energy; print(request_energy.__version__)'
```

For source installation, replace the wheel argument with `.` from this checkout.
Both commands work independently of the experiment automation. The SDK's
`README.md` contains replay examples and standalone tests. Do not assume this
development distribution exists on PyPI. The historical v0.2.0 tag retains the
original prototype wheel; this branch needs the failure-reporting API in 0.2.1.

For Docker, install in the container or mount the wheel and install with that
container's interpreter, as shown in [README.md](README.md). A host-only install
does not provide the dependency to container workers. Keep an installed SDK
when using native-only `SGLANG_ENABLE_STEP_TRACE`; disabling both native and
canonical tracing does not import the SDK.

Use separate fresh output directories for `SGLANG_STEP_TRACE_DIR` and
`REQUEST_ENERGY_TRACE_DIR`. Canonical tracing additionally requires a unique
`REQUEST_ENERGY_INSTANCE_ID` shared by ranks. See [CANONICAL_TRACE.md](CANONICAL_TRACE.md)
for the native checker, unchanged plotter, cross-format check and known limits.

Run CPU regressions with the SDK installed:

```bash
python -m pytest energy_attribution/tests -q
```

These tests execute the actual scheduler dispatch methods with external
CUDA/model substitutes and test native/canonical serialization. Native GPU
serving, conservation and live/replay results are recorded separately in
[VALIDATION.md](VALIDATION.md); they do not establish physical request accuracy.
