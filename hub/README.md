# RFDesignSchema v0.1 — RF-Agent Stage 0 Starter

## RF-Agent 四层 RAG 检索库

在项目根目录运行 `./hub/rag/rag.ps1 search "三频 DMS 滤波器如何嵌入耦合器"`。层级定义、证据类型、Agent 接入和入库流程见[检索库使用说明](rag/README.md)。

ADS 2026 元件名、参数用法、原理图扫频、Momentum 电流图和项目网表审核可用 `--topic ads` 查询。[ADS 专题与检索示例](rag/ads/README.md)

## This archive contains

- `schemas/`: Five self-contained JSON Schema Draft 2020-12 definitions: DesignSpec, GeometrySpec, SimulationResult, FeedbackReport and an optional MeasurementResult (for hardware).
- `examples/`: One demonstrative design, two **abstract (incomplete)** Geometry IR states, and paired synthetic SimulationResult / FeedbackReport objects.
- `data/synthetic/`: Two analytic 4-port Touchstone files. **These are NOT HFSS simulations and NOT VNA measurements.** Even if the synthetic responses satisfy passivity, no real fabricated coupler is implied.
- `docs/public_data_sources.json`: Links to public standards, reproducible examples, and third-party datasets. **External files have not been repackaged.**
- `scripts/validate_examples.py`: Schema and cross-reference validation, checks file hashes, Touchstone 4-port point counts, port order, frequencies and the mock computed metrics.

## Installation / running on Windows

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install 'jsonschema>=4.20'
python scripts/validate_examples.py
```

No HFSS is required for this test. `numpy` and `scikit-rf` are recommended for proper Touchstone network analysis but not required by this basic validator.

## How to replace synthetic data with HFSS data

1. Create a *real* parameterized HFSS project; save its geometry/topology and port map in your own extended GeometrySpec.
2. Export S4P, record the real relative path, SHA256, run setup and AEDT/PyAEDT versions.
3. Set `data_origin=fullwave_simulation` and `solver=HFSS` **only after** a genuine solve. Do not reuse the synthetic `SimulationResult` with a renamed solver.
4. Recompute metrics from raw S parameters over the designated band, do not let the LLM write numeric physics results.
5. Version the report with input result_id and objective definition.
6. For actual hardware, create a MeasurementResult with VNA calibration method, reference plane, deembedding, temperature, and prototype ID.

## Notes / limitations

- The GeometrySpec shown here is a schema and illustrative skeleton, **not a valid executable geometry representation**. Expand it with segment endpoints, layer, polygons, stackup and port terminal geometry before connecting Builder.
- Every measurement must identify the physical port mapping. `S31/S21` sign is explicitly documented in the analytic demo; real port ordering must be verified.
- PVS v0.1 uses a simple demonstration normalization: exp(-sum(positive deviations in dB/degree)). Production research should use metric-specific scales and preregistered constraints.
- The two synthetic S4P files are independent analytic fixtures, NOT evidence that the example parameter change caused a physical improvement.
- The illustrative manufacturing rules are not an official board acceptance determination; check process, layer, thickness and batch quotes.
- The `schema` `$id` uses `example.invalid` as a non-resolving offline identifier; replace when publishing schemas.
- Cross-document validation includes script-level checks; JSON Schema alone cannot enforce file hashes, physical conservation and referential integrity.
- This initial sample is not a publishable benchmark and has no evidence of generalization.
