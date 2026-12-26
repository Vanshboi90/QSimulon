# QSimulon — AI-Assisted Quantum Circuit Simulation & Visualization Platform

**QSimulon** is a quantum circuit simulation, visualization, and analysis platform featuring a high-performance Python quantum linear algebra engine, a Flask REST API backend, and a modern React.js visual composer.

---

## 🏛️ System Architecture

```text
                                QSIMULON
                                   │
                            React Frontend
                                   │
              ┌────────────────────┼────────────────────┐
          Composer             Analytics             Code Gen
              │                    │                    │
              └────────────────────┼────────────────────┘
                                   │
                              REST API
                                   │
                            Flask Backend
                                   │
                          Circuit Validator
                                   │
                          Quantum Simulator
                                   │
                    ┌──────────────┼──────────────┐
              StateVector     Measurement     Unitary Matrix
                    │              │
                    └──────┬───────┘
                           │
                      JSON Response
                           │
                       React UI
```

---

## ⚙️ Features & Capabilities

- **React Circuit Composer**: Interactive grid for composing quantum circuits, dragging gates, setting rotation angles, and playback step execution.
- **Python Quantum Simulator**: NumPy-based first-principles linear algebra engine handling $n$-qubit statevectors, unitaries, and measurements.
- **Unitary Matrix Renderer**: Calculates exact $2^n \times 2^n$ Unitary Transformation Matrices ($U$) for complete circuits via `POST /api/circuit/matrix`.
- **Measurement Sampling**: Born-rule random shot sampling generating real measurement histograms (`POST /api/circuit/simulate`).
- **3D Bloch Sphere Renderer**: Interactive 3D Bloch sphere displaying reduced density matrix vectors $[X, Y, Z]$ and angles $\theta, \phi$.
- **Circuit Save & Load**: Persists circuits to disk in `saved_circuits/` (`POST /api/circuit/save`, `POST /api/circuit/load`).
- **Circuit Optimizer**: Identifies and simplifies redundant gates (`POST /api/circuit/optimize`).
- **AI Health Analyzer**: Computes circuit depth, gate counts, entanglement, and health metrics (`POST /api/circuit/analyze`).
- **Python Code Generator**: Real-time export of circuits into executable Python scripts using the native `simulator` API.

---

## 🚪 REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` or `/api/health` | Health check & system metadata |
| `POST` | `/api/circuit/simulate` | Simulates circuit, returns statevector, probabilities & shot counts |
| `POST` | `/api/circuit/matrix` | Computes $2^n \times 2^n$ Unitary Transformation Matrix $U$ |
| `POST` | `/api/circuit/save` | Saves circuit to JSON file in `saved_circuits/` |
| `POST` | `/api/circuit/load` | Loads saved circuit file by filename |
| `POST` | `/api/circuit/analyze` | Evaluates circuit depth, metrics, and health score |
| `POST` | `/api/circuit/optimize` | Optimizes and simplifies circuit gate sequence |

---

## ⚛️ Supported Gates

- **Single Qubit**: `H`, `X`, `Y`, `Z`, `S`, `T`
- **Rotation Gates**: `RX(θ)`, `RY(θ)`, `RZ(θ)`, `PHASE(θ)`
- **Controlled & Multi-Qubit**: `CNOT` (CX), `CZ`, `SWAP`, `CCNOT` (Toffoli / CCX)
- **Measurement**: `M` (Z-basis measurement)

---

## 🚀 Quickstart & Installation

### Prerequisites
- Python 3.12+
- Node.js (optional, for frontend development)

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Start Backend Flask Server
```bash
py server.py
```
*Server runs on `http://localhost:5000`.*

### 3. Start Frontend (React / Vite)
```bash
npm install
npm run dev
```
*Or open [`index.html`](file:///c:/Users/saksh/OneDrive/Desktop/Qsimulon/index.html) in your browser.*

---

## 🧪 Running Tests

Run the full pytest suite (1,265+ unit tests):

```bash
py -m pytest
```

Run the runnable demonstration script:

```bash
py example.py
```
