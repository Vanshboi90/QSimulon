# QSimulon (QuantumSim) — Full System Architecture & Design

This document describes the complete end-to-end architecture of **QSimulon**, detailing every layer, module dependency, REST API connection, data flow sequence, canonical schema, and quantum-linear-algebra engine design.

---

## 1. High-Level System Architecture

QSimulon follows a **decoupled 3-tier architecture**:
1. **Presentation Layer (React 19 + Vite 8 IDE)** — Visual circuit composer, gate palette, 3D Bloch sphere canvas, Plotly charts, optimizer/health views, and code exporter.
2. **HTTP API Gateway (Flask 3+)** — Stateless JSON boundary handling CORS, schema validation, path-traversal protection, error translation, and orchestration.
3. **Quantum Core & Analytics Engine (Python 3.12 + NumPy)** — Pure linear-algebra statevector engine, gate registry, Born-rule measurement, algebraic optimizer, deterministic/AI-assisted analyzer, and Qiskit code generator.

```mermaid
flowchart TB
    subgraph FE["Frontend — React 19 + Vite 8 Visual IDE (frontend/src/)"]
        APP["App.jsx (Global Circuit & View State)"]
        NAV["Navbar.jsx (Navigation, Presets, Backend Health Poll)"]
        SIM_PAGE["pages/Simulator.jsx (Grid, Undo/Redo, Toolbar)"]
        GRID["CircuitGrid.jsx & GatePalette.jsx"]
        SER["utils/circuitSerializer.js (gridToCircuit / circuitToGrid)"]
        RES["ResultsPanel.jsx (StateVector, ProbabilityChart, Histogram, BlochSphere, MatrixViewer, Step History)"]
        OPT_UI["OptimizationPanel.jsx"]
        HLT_UI["CircuitHealth.jsx"]
        EXP_UI["CodeExport.jsx"]
        API_JS["services/api.js (QuantumSimAPI fetch client)"]

        APP --> NAV
        APP --> SIM_PAGE
        APP --> OPT_UI
        APP --> HLT_UI
        APP --> EXP_UI
        SIM_PAGE --> GRID
        SIM_PAGE --> RES
        SIM_PAGE --> SER
        SIM_PAGE --> API_JS
        APP --> API_JS
        EXP_UI --> API_JS
    end

    subgraph BE["Backend — Flask REST API Gateway (quantumsim/simulator/server.py)"]
        FLASK["create_app() / Routes & Error Handlers"]
        SEC["_resolve_saved_circuit_path() (werkzeug secure_filename)"]
        ADAPT["_circuit_operations_for_engine()"]
        JSON_SAFE["_json_safe()"]
    end

    subgraph CORE["Core Quantum & Analysis Modules (quantumsim/simulator/)"]
        SL["save_load.py (circuit_from_dict / circuit_to_dict / save_circuit / load_circuit)"]
        CIR["circuit.py (Circuit & CircuitOperation)"]
        VAL["validator.py (validate_circuit / ValidationReport)"]
        GATES["gates.py (GATE_REGISTRY / RX,RY,RZ,PHASE + lru_cache)"]
        QSIM["simulator.py (QuantumSimulator / compute_unitary / bloch_data)"]
        GENG["gate_engine.py (GateEngine / expand_gate / apply_operations)"]
        SV["statevector.py (StateVector / apply_unitary / reduced_density_matrix)"]
        QUB["qubit.py (Qubit)"]
        MEAS["measurement.py (measure / measure_qubit / sample / expectation_value)"]
        OPT["optimizer.py (CircuitOptimizer)"]
        MET["metrics.py (CircuitMetrics / ComplexityScore)"]
        ANA["analyzer.py (CircuitAnalyzer / _compute_health_score / AIProvider)"]
        HRP["health_report.py (HealthReport)"]
        CGEN["code_generater.py (CodeGenerator)"]
        VIS["Visualization/ (bloch.py, histogram.py, statevectorplot.py, step_visualizer.py)"]
        UTIL["utils.py (normalize, is_unitary, tensor_product, probability_distribution)"]
    end

    subgraph EXT["External Storage & Optional AI Services"]
        DISK[("saved_circuits/*.json")]
        LLM["Optional LLM APIs (OpenAI / Google Gemini)"]
    end

    API_JS -- "HTTP JSON (127.0.0.1:5000)" --> FLASK
    FLASK --> SEC
    FLASK --> ADAPT
    FLASK --> JSON_SAFE

    FLASK --> SL
    FLASK --> QSIM
    FLASK --> MEAS
    FLASK --> OPT
    FLASK --> ANA
    FLASK --> HRP
    FLASK --> CGEN

    SL --> CIR
    SL --> DISK
    CIR --> GATES
    QSIM --> SV
    QSIM --> GATES
    QSIM --> MEAS
    QSIM --> VAL
    QSIM --> VIS
    QSIM --> UTIL
    GENG --> SV
    GENG --> GATES
    GENG --> UTIL
    SV --> QUB
    SV --> UTIL
    OPT --> CIR
    OPT --> GATES
    OPT --> VAL
    OPT -. "verify_equivalence()" .-> GENG
    ANA --> VAL
    ANA --> MET
    ANA --> OPT
    ANA -. "optional use_ai=True" .-> LLM
    HRP --> ANA
    CGEN --> GATES
```

---

## 2. Frontend Architecture & Component Wiring

The frontend lives in `frontend/src/` and manages the visual circuit state centrally in `App.jsx` before dispatching requests via `QuantumSimAPI` (`services/api.js`).

```mermaid
flowchart LR
    subgraph State["Central App State (App.jsx)"]
        CD["circuitData (Canonical JSON)"]
        NQ["numQubits (1..4)"]
        HR["healthReport"]
        OR["optimizationResult"]
        MD["matrixData"]
        BS["backendStatus ('connected' | 'offline' | 'checking')"]
    end

    subgraph Pages["Views / Pages"]
        HOME["Home.jsx"]
        SIM["Simulator.jsx"]
        HEALTH["CircuitHealth.jsx"]
        OPT["OptimizationPanel.jsx"]
        MAT["MatrixViewer.jsx"]
        CODE["CodeExport.jsx"]
        DOCS["Documentation.jsx"]
        ABOUT["About.jsx"]
    end

    subgraph SimChild["Simulator Workspace Components"]
        PAL["GatePalette.jsx (Drag / Click Select)"]
        TB["CircuitToolbar.jsx (Run, Shots, Seed, History, Undo/Redo, Save/Load)"]
        CG["CircuitGrid.jsx + Gate.jsx + ControlGate.jsx + ParameterModal.jsx"]
        SLM["SaveLoadModal.jsx (Disk JSON & Browser LocalStorage)"]
        RP["ResultsPanel.jsx"]
    end

    subgraph Tabs["ResultsPanel Tabs"]
        T1["StateVector.jsx & ProbabilityChart.jsx"]
        T2["MeasurementHistogram.jsx"]
        T3["BlochSphere.jsx (Interactive 3D Canvas)"]
        T4["MatrixViewer.jsx"]
        T5["Step History Scrubber"]
    end

    CD <--> SIM
    NQ <--> SIM
    SIM --> PAL
    SIM --> TB
    SIM --> CG
    SIM --> SLM
    SIM --> RP
    RP --> Tabs
    State --> Pages
```

### Key Frontend Data Transformations
- **2D Grid $\leftrightarrow$ Canonical Circuit JSON (`utils/circuitSerializer.js`):**
  - The visual editor maintains a 2D array `grid[colIndex][qubitIndex]`.
  - `gridToCircuit(numQubits, grid)` scans columns left-to-right, resolves multi-qubit gate controls/targets (`CNOT`, `CZ`, `SWAP`, `CCX`, `CSWAP`) and parameterized `theta` expressions via `parseAngleExpression()`, and outputs the canonical v1 schema.
  - `circuitToGrid(circuit, minCols)` performs the inverse mapping when loading presets (`utils/presets.js`), saved JSON files, or optimizer outputs.
- **Health Polling:** `App.jsx` polls `GET /` every `15,000 ms` to update the connection indicator and `max_qubits` cap.

---

## 3. Backend Module Layers & Separation of Concerns

Each Python module under `quantumsim/simulator/` has a strict single responsibility and avoids circular dependencies:

| Layer | Modules | Responsibility | Forbidden Concerns |
|---|---|---|---|
| **Layer 0: Math & Primitives** | `utils.py`, `qubit.py`, `statevector.py` | Complex normalization, Kronecker products, $2^n$ dense amplitudes, tensor contractions (`np.tensordot`), partial trace (`np.einsum`), fidelity | No circuit objects, no HTTP, no UI |
| **Layer 1: Gate Definitions** | `gates.py` | Immutable `Gate` value objects, `GATE_REGISTRY`, alias resolution, `lru_cache(maxsize=256)` read-only matrices for `RX`/`RY`/`RZ`/`PHASE` | Never mutates or applies itself to a `StateVector` |
| **Layer 2: Structural Description & Validation** | `circuit.py`, `validator.py`, `save_load.py` | `Circuit` / `CircuitOperation` immutable records, 1–4 qubit bounds, `ValidationReport` error/warning codes, JSON v1 serialization | Never executes gates or simulates quantum states |
| **Layer 3: Execution & Measurement** | `gate_engine.py`, `measurement.py`, `simulator.py` | Stateless gate expansion (`GateEngine`), Born-rule sampling & projective collapse (`measurement`), stateful simulation orchestration + `compute_unitary` + `bloch_data` (`QuantumSimulator`) | No Flask routes, no React formatting |
| **Layer 4: Optimization, Analysis & Export** | `optimizer.py`, `metrics.py`, `analyzer.py`, `health_report.py`, `code_generater.py`, `Visualization/*` | Algebraic rewrite passes, complexity & health scoring, hallucination-controlled LLM enrichment, Qiskit Python export, Plotly/JSON plot models | Never modifies input `Circuit` in place (except explicit `optimize_in_place`) |
| **Layer 5: HTTP Transport** | `server.py` | Flask `create_app()` factory, request parsing, response wrapping (`{"success": true, "data": ...}`), exception-to-HTTP status mapping (`400`/`404`/`405`/`413`/`500`), CORS, filename sanitization | Zero quantum math, zero validation rules, zero optimization logic |

---

## 4. End-to-End Request & Data Flow Sequences

### A. Circuit Simulation & Unitary Matrix Flow (`POST /api/circuit/simulate` & `/api/circuit/matrix`)

```mermaid
sequenceDiagram
    actor User
    participant Grid as Simulator.jsx / circuitSerializer.js
    participant API as api.js
    participant Flask as server.py
    participant SaveLoad as save_load.py
    participant Sim as QuantumSimulator (simulator.py)
    participant SV as StateVector (statevector.py)
    participant Meas as measurement.py

    User->>Grid: Places gates & clicks "Run Simulation"
    Grid->>Grid: gridToCircuit(numQubits, grid)
    Grid->>API: simulateCircuit(circuit, {shots, seed, include_history})
    API->>Flask: POST /api/circuit/simulate (JSON)
    Flask->>SaveLoad: circuit_from_dict(body["circuit"])
    SaveLoad-->>Flask: Validated Circuit object
    Flask->>Sim: QuantumSimulator(circuit.num_qubits)
    Flask->>Sim: load_circuit(_circuit_operations_for_engine(circuit))
    Sim->>Sim: Validate ops & resolve gates via gates.get_gate()
    Flask->>Sim: run()
    loop For each operation
        alt Gate is MEASURE / M
            Sim->>Meas: measure_qubit(state, target)
            Meas->>SV: apply_unitary(projector, validate=False) + normalize()
        else Unitary Gate
            Sim->>SV: apply_unitary(gate.matrix, targets + controls)
            SV->>SV: np.tensordot + np.transpose
        end
        Sim->>Sim: Record HistoryEntry snapshot
    end
    Flask->>Sim: export_results()
    Sim->>Sim: compute_unitary() (evolves |0..0> .. |1..1>)
    alt Circuit contains MEASURE gates
        Flask->>Sim: Re-run shot-by-shot for collapsed shot counts
    else Purely unitary circuit
        Flask->>Meas: sample(current_state, shots, seed)
    end
    Flask->>Sim: bloch_data(q) for each qubit q
    Sim->>SV: reduced_density_matrix(q) via np.einsum
    Flask-->>API: 200 {"success": true, "data": {statevector, probabilities, counts, bloch, unitary_matrix, history, ...}}
    API-->>Grid: Updates ResultsPanel tabs
```

### B. Circuit Optimization Flow (`POST /api/circuit/optimize`)

```mermaid
sequenceDiagram
    participant UI as OptimizationPanel.jsx
    participant Flask as server.py
    participant Opt as CircuitOptimizer (optimizer.py)
    participant Val as validator.py

    UI->>Flask: POST /api/circuit/optimize {circuit}
    Flask->>Opt: CircuitOptimizer().optimize(circuit)
    loop Fixed-point iteration (up to max_passes=10)
        Opt->>Opt: 1. _remove_identity_gates() [I, R(0), PHASE(2πk)]
        Opt->>Opt: 2. _cancel_inverse_gates() [O(n) per-qubit stack scan]
        Opt->>Opt: 3. _combine_rotations() [RX(a)+RX(b) -> RX(a+b)]
        Opt->>Opt: 4. _reorder_independent_gates() [optional ASAP]
    end
    Opt->>Opt: _rebuild_circuit() via Circuit.add_gate()
    Opt->>Val: validate_circuit(operations, num_qubits)
    Val-->>Opt: ValidationReport (raises OptimizationError if invalid)
    Opt-->>Flask: OptimizationResult (new Circuit + OptimizationStats)
    Flask-->>UI: 200 {"success": true, "data": {changed, gates_removed, depth_reduction, circuit, ...}}
```

### C. Deterministic-First AI Health Analysis Flow (`POST /api/circuit/analyze`)

```mermaid
flowchart LR
    REQ["POST /api/circuit/analyze {circuit, use_ai}"] --> VAL["validator.validate_circuit()"]
    REQ --> MET["metrics.compute_circuit_metrics() & compute_complexity_score()"]
    VAL --> SCORE["_compute_health_score() (100 - penalties)"]
    MET --> SCORE
    VAL --> RULES["_rule_based_findings()"]
    MET --> RULES

    SCORE --> CHECK{"use_ai == True AND provider configured?"}
    RULES --> CHECK

    CHECK -- "No / Fallback on error" --> REP["HealthReport.from_analysis()"]
    CHECK -- "Yes" --> PROMPT["build_analysis_prompt(verified_facts_json)"]
    PROMPT --> AI["OpenAIProvider / GeminiProvider"]
    AI --> PARSE["_parse_ai_response() (JSON schema check)"]
    PARSE -- "Valid" --> MERGE["Merge summary/text (never alters numeric metrics)"]
    PARSE -- "Malformed / Error" --> REP
    MERGE --> REP
    REP --> RESP["200 JSON Response (sections + dashboard_summary)"]
```

---

## 5. Canonical Data Schemas & Contracts

### 1. Canonical Circuit Schema (`schema_version: 1`)
Shared across `circuitSerializer.js`, `save_load.py`, `circuit.py`, and all `POST /api/circuit/*` endpoints:

```json
{
  "schema_version": 1,
  "num_qubits": 2,
  "operations": [
    {
      "gate_name": "H",
      "targets": [0],
      "controls": [],
      "theta": null,
      "step": 0
    },
    {
      "gate_name": "CNOT",
      "targets": [1],
      "controls": [0],
      "theta": null,
      "step": 1
    }
  ]
}
```

### 2. Standard API Response Envelope (`server.py`)
Every HTTP response uses a uniform envelope:
- **Success:** `{"success": true, "data": { ... }}`
- **Failure:** `{"success": false, "error": "<summary>", "details": "<context>"}` (stack traces are never leaked; client validation/circuit errors map to `400`, missing files to `404`, oversized payloads `>2 MB` to `413`, unexpected server errors to `500`).

### 3. Simulation Data Payload (`data` from `/api/circuit/simulate`)
- `statevector`: `{"num_qubits": int, "amplitudes": [{"re": float, "im": float}, ...]}`
- `probabilities`: `{"|00>": float, ...}`
- `counts`: `{"00": int, ...}` (when `shots` is provided)
- `bloch`: list of per-qubit dicts `{"x", "y", "z", "length", "purity", "reduced_purity", "theta", "phi", "has_valid_direction"}`
- `unitary_matrix`: `{"dimension": "4 × 4", "basis_states": [...], "unitary_matrix": [[str]], "raw_matrix": [[{"re", "im"}]], "is_unitary": bool}`
- `statistics`: gate counts, active/unused qubits, `qubit_utilization`, `circuit_depth`, `execution_time_seconds`, `memory_usage_bytes`, `dominant_state`
- `state_plot`: pre-formatted amplitude real/imag/magnitude/phase vectors from `StateVectorPlot`
- `history`: optional list of per-step state snapshots (when `include_history: true`)

---

## 6. Core Engine Algorithms & Mechanics

### 1. Tensor Contraction in `StateVector.apply_unitary` (`statevector.py`)
To apply a $k$-qubit unitary $G$ to `target_qubits` on an $n$-qubit state $|\psi\rangle$:
1. Reshape `amplitudes` ($2^n$) $\rightarrow$ `state_tensor` of shape $(2, 2, \dots, 2)$ ($n$ axes).
2. Reshape $G$ ($2^k \times 2^k$) $\rightarrow$ `gate_tensor` of shape $(2, \dots, 2)$ ($2k$ axes: $k$ output, $k$ input).
3. Contract the $k$ input axes of `gate_tensor` with `target_qubits` of `state_tensor` via `np.tensordot`.
4. Compute `restore_permutation = np.argsort(target_qubits + remaining_axes)` and transpose back to original qubit order, then flatten to $2^n$.

### 2. Generic Gate Expansion in `GateEngine.expand_gate` (`gate_engine.py`)
When a full $2^n \times 2^n$ matrix is needed for arbitrary non-adjacent `ordered_qubits`:
$$U_{\text{expanded}} = P^T \left( G \otimes I_{2^{n-k}} \right) P$$
where $P$ is a cached computational-basis permutation matrix (`_basis_permutation_matrix`) mapping standard order $(0, \dots, n-1)$ into `(ordered_qubits + remaining_qubits)`.

### 3. Partial Trace & Reduced Bloch Vector (`statevector.py` & `simulator.py`)
For qubit $q$ in an $n$-qubit pure state $|\psi\rangle$:
1. Construct an `np.einsum` string tracing out all axes $a \ne q$ between $|\psi\rangle$ and $\langle\psi|$ to obtain the $2 \times 2$ reduced density matrix $\rho_q$.
2. Project onto Pauli basis:
   - $x = 2\,\text{Re}(\rho_{01})$
   - $y = -2\,\text{Im}(\rho_{01})$
   - $z = \rho_{00} - \rho_{11}$
   - $r = \sqrt{x^2 + y^2 + z^2}$
   - $\text{purity} = \text{Tr}(\rho_q^2)$

### 4. $O(n)$ Commutation-Aware Gate Cancellation (`optimizer.py`)
`CircuitOptimizer._scan_and_merge` keeps a stack of active result indices per qubit. When scanning operation `curr` touching qubits $Q$:
- It checks if every $q \in Q$ has the **exact same** predecessor operation `prev` on top of its stack and `prev.all_qubits == curr.all_qubits`.
- If yes, no intermediate operation touched any qubit in $Q$ (any operations between `prev` and `curr` acted on disjoint qubits and therefore commute), so `prev` and `curr` are safely treated as adjacent for cancellation or rotation merging.

---

## 7. Security, Performance & Extensibility Design

- **Path Traversal Prevention (`server.py`):** `_resolve_saved_circuit_path` rejects `..` path components, normalizes filenames with `werkzeug.utils.secure_filename`, enforces `.json` extension, and validates `candidate.relative_to(save_root)`.
- **Safe Deserialization & Parsing:** No `pickle`, `eval`, or `exec` anywhere in Python (`save_load.py`, `server.py`). Frontend `parseAngleExpression` validates expressions against `/^[0-9.+\-*/()]+$/` before parsing.
- **Matrix Immutability & Caching (`gates.py`, `gate_engine.py`):** Parameterized matrices (`RX`, `RY`, `RZ`, `PHASE`), identity matrices, and permutation matrices are cached with `functools.lru_cache` and flagged read-only (`setflags(write=False)`). `Gate.matrix` returns a defensive `.copy()`.
- **Extensibility Seams:**
  - `GateEngine._array_module = np` provides a documented seam for swapping in GPU/sparse array backends (e.g., CuPy or JAX).
  - `AIProvider` abstract base class (`analyzer.py`) allows adding new LLM backends without altering scoring or validation logic.
  - `CodeGenerator.SUPPORTED_LANGUAGES` (`code_generater.py`) isolates language targets so OpenQASM or Cirq emitters can be plugged in cleanly.
