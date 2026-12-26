<div align="center">

# ⚛️ QSimulon

**AI-Assisted Quantum Circuit Simulation, Visualization & Analysis Platform**

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vite.dev/)
[![Flask](https://img.shields.io/badge/Flask-3.0%2B-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26%2B-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pytest](https://img.shields.io/badge/Tests-23%20Suites-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)

*Design, simulate, optimize, and inspect multi-qubit quantum circuits from first principles — with an interactive React IDE, a NumPy linear-algebra engine, 3D Bloch spheres, unitary matrix inspection, and Qiskit/Python code export.*

[Architecture](ARCHITECTURE.md) • [Features](#-features) • [API Reference](#-rest-api-endpoints) • [Quickstart](#-quickstart) • [Testing](#-running-tests)

</div>

---

## ✨ Overview

**QSimulon** is a full-stack quantum computing workbench built on a decoupled 3-tier architecture:

1. **Visual Quantum IDE (`frontend/`)** — A React 19 + Vite 8 composer featuring drag-and-drop gate placement, parameterized rotations, undo/redo history, 3D Bloch sphere visualization, Plotly probability & measurement charts, unitary matrix inspection, and live code export.
2. **REST API Gateway (`quantumsim/simulator/server.py`)** — A stateless Flask 3+ JSON API handling circuit validation, simulation, optimization, health scoring, persistence, and export.
3. **Quantum Core & Analytics Engine (`quantumsim/simulator/`)** — A pure NumPy statevector simulator built from first principles with Born-rule shot sampling, algebraic circuit optimization, complexity/health metrics, and optional LLM-assisted analysis.

---

## 🏛️ System Architecture

```mermaid
flowchart TB
    FE["React 19 + Vite 8 Visual IDE<br/>(frontend/src/)"]
    BE["Flask REST API Gateway<br/>(quantumsim/simulator/server.py)"]
    CORE["Quantum Core & Analytics Engine<br/>(StateVector · GateEngine · Optimizer · Analyzer · CodeGen)"]
    STORE[("saved_circuits/*.json")]

    FE -- "HTTP JSON (:5000)" --> BE
    BE --> CORE
    BE --> STORE
```

For a deep dive into module dependencies, canonical JSON schemas, and data-flow sequences, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 📸 Screenshots

| Quantum Circuit Composer | Simulation Results & Statevector |
|---|---|
| ![Simulator Workspace](docs/screenshots/simulator-workspace.png) | ![Simulator Results](docs/screenshots/simulator-results.png) |

| 3D Bloch Sphere Representation | Home & Code Export |
|---|---|
| ![3D Bloch Sphere](docs/screenshots/bloch-sphere.png) | ![Home Page](docs/screenshots/home-page.png) |

<details>
<summary>More views: Code Export</summary>

![Code Export](docs/screenshots/code-export.png)

</details>

---

## 🚀 Features

- **Interactive Circuit Composer**: Multi-qubit grid with single-qubit, parameterized rotation, controlled, and measurement gates, plus built-in circuit presets.
- **First-Principles Statevector Engine**: Exact $n$-qubit statevector evolution, tensor-product gate expansion, and reduced density matrices via NumPy.
- **3D Bloch Sphere & Visualizations**: Interactive 3D Bloch sphere (`[X, Y, Z]`, $\theta$, $\phi$), statevector amplitude plots, probability distributions, and step-by-step execution playback.
- **Unitary Matrix Inspector**: Computes the full $2^n \times 2^n$ unitary transformation matrix $U$ for any circuit.
- **Born-Rule Shot Sampling**: Simulates realistic Z-basis measurement shots and renders measurement histograms.
- **Algebraic Circuit Optimizer**: Cancels redundant gates, merges rotations, and optionally verifies unitary equivalence.
- **Circuit Health & Complexity Analyzer**: Evaluates circuit depth, gate counts, entanglement, and overall health score (with optional AI-assisted insights).
- **Code Export & Persistence**: Export circuits to executable Python/Qiskit code and save/load circuits as JSON.

---

## ⚛️ Supported Gates

| Category | Gates |
|---|---|
| **Single-Qubit** | `H`, `X`, `Y`, `Z`, `S`, `T` |
| **Parameterized Rotation** | `RX(θ)`, `RY(θ)`, `RZ(θ)`, `PHASE(θ)` |
| **Controlled & Multi-Qubit** | `CNOT` (`CX`), `CZ`, `SWAP`, `CCNOT` (`Toffoli` / `CCX`) |
| **Measurement** | `M` (Z-basis measurement) |

---

## 🚪 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Health check & system metadata |
| `POST` | `/api/circuit/simulate` | Simulates circuit; returns statevector, probabilities & shot histogram |
| `POST` | `/api/circuit/matrix` | Computes the $2^n \times 2^n$ unitary transformation matrix $U$ |
| `POST` | `/api/circuit/analyze` | Evaluates circuit depth, complexity metrics & health score |
| `POST` | `/api/circuit/optimize` | Optimizes and simplifies the circuit gate sequence |
| `POST` | `/api/circuit/export` | Generates executable Python / Qiskit code from the circuit |
| `POST` | `/api/circuit/save` | Saves a circuit definition to `saved_circuits/` |
| `POST` | `/api/circuit/load` | Loads a saved circuit JSON file by filename |

---

## 📁 Project Structure

```text
QSimulon/
├── ARCHITECTURE.md              # Detailed system & module architecture
├── README.md                    # Project documentation
├── frontend/                    # React 19 + Vite 8 visual IDE
│   ├── public/
│   ├── src/
│   │   ├── components/          # CircuitGrid, BlochSphere, MatrixViewer, etc.
│   │   ├── pages/               # Home, Simulator, Documentation, About
│   │   ├── services/            # QuantumSimAPI REST client
│   │   └── utils/               # Circuit serializer & presets
│   └── package.json
└── quantumsim/                  # Python backend & quantum engine
    ├── simulator/
    │   ├── server.py            # Flask REST API server
    │   ├── simulator.py         # QuantumSimulator core
    │   ├── gate_engine.py       # Gate expansion & execution
    │   ├── gates.py             # Gate definitions & registry
    │   ├── statevector.py       # Statevector & reduced density matrix
    │   ├── measurement.py       # Born-rule sampling & expectation values
    │   ├── optimizer.py         # Algebraic circuit optimizer
    │   ├── analyzer.py          # Complexity & health analyzer
    │   ├── code_generater.py    # Python / Qiskit code exporter
    │   └── Visualization/       # Bloch, histogram, statevector & step plots
    ├── tests/                   # 23 pytest test modules
    ├── example.py               # Standalone runnable demo
    └── requirements.txt
```

---

## 🛠️ Quickstart

### Prerequisites
- **Python 3.12+**
- **Node.js 18+** & **npm**

### 1. Clone the Repository
```bash
git clone https://github.com/Vanshboi90/QSimulon.git
cd QSimulon
```

### 2. Start the Backend (Flask + Quantum Engine)
```bash
cd quantumsim
pip install -r requirements.txt
python -m simulator.server
```
> Backend API runs at `http://127.0.0.1:5000`.

### 3. Start the Frontend (React + Vite)
In a new terminal:
```bash
cd frontend
npm install
npm run dev
```
> Frontend IDE runs at `http://localhost:5173`.

---

## 🧪 Running Tests

Run the backend test suite from the `quantumsim/` directory:

```bash
cd quantumsim
python -m pytest
```

Run the standalone Python simulation example:

```bash
cd quantumsim
python example.py
```

---

<div align="center">
Built with ❤️ for Quantum Computing Exploration
</div>
