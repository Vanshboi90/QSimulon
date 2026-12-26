/**
 * api.js - Centralized HTTP client for QuantumSim Flask Backend.
 * Communicates directly with the backend API at http://127.0.0.1:5000
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000';

class QuantumSimAPI {
  constructor(baseUrl = BASE_URL) {
    this.baseUrl = baseUrl;
  }

  /**
   * Internal fetch wrapper with standardized error handling and timeouts
   */
  async request(endpoint, options = {}) {
    const url = `${this.baseUrl}${endpoint}`;
    const headers = {
      'Content-Type': 'application/json',
      ...options.headers,
    };

    try {
      const response = await fetch(url, {
        ...options,
        headers,
      });

      const contentType = response.headers.get('content-type');
      let data = null;
      if (contentType && contentType.includes('application/json')) {
        data = await response.json();
      } else {
        const text = await response.text();
        try {
          data = JSON.parse(text);
        } catch {
          data = { success: response.ok, rawText: text };
        }
      }

      if (!response.ok) {
        const errorMessage = (data && data.error) || (data && data.details) || `HTTP error ${response.status}: ${response.statusText}`;
        const error = new Error(errorMessage);
        error.status = response.status;
        error.details = data && data.details;
        error.data = data;
        throw error;
      }

      return data;
    } catch (err) {
      if (err.name === 'TypeError' && err.message.includes('fetch')) {
        const networkError = new Error('Backend server is offline or unreachable at ' + this.baseUrl);
        networkError.isNetworkError = true;
        throw networkError;
      }
      throw err;
    }
  }

  /**
   * Health check endpoint: GET /
   */
  async checkHealth() {
    return this.request('/');
  }

  /**
   * Simulate a quantum circuit: POST /api/circuit/simulate
   * @param {Object} circuit - Canonical circuit schema object
   * @param {Object} options - { shots: 1000, seed: 42, include_history: true }
   */
  async simulateCircuit(circuit, options = {}) {
    const payload = {
      circuit,
      shots: options.shots !== undefined ? parseInt(options.shots, 10) : undefined,
      seed: options.seed !== undefined && options.seed !== '' ? parseInt(options.seed, 10) : undefined,
      include_history: Boolean(options.include_history ?? true),
    };

    // Clean undefined fields
    if (payload.shots === undefined || isNaN(payload.shots)) delete payload.shots;
    if (payload.seed === undefined || isNaN(payload.seed)) delete payload.seed;

    return this.request('/api/circuit/simulate', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  }

  /**
   * Compute exact Unitary Matrix: POST /api/circuit/matrix
   */
  async calculateMatrix(circuit) {
    const operations = circuit.operations || [];
    const gates = operations.map((op) => ({
      type: op.gate_name,
      gate_name: op.gate_name,
      target: op.targets && op.targets.length > 0 ? op.targets[0] : 0,
      control: op.controls && op.controls.length > 0 ? op.controls[0] : 0,
      targets: op.targets,
      controls: op.controls,
      theta: op.theta !== null && op.theta !== undefined ? op.theta : undefined,
    }));

    return this.request('/api/circuit/matrix', {
      method: 'POST',
      body: JSON.stringify({
        circuit,
        numQubits: circuit.num_qubits,
        gates,
      }),
    });
  }

  /**
   * Save circuit to backend filesystem: POST /api/circuit/save
   */
  async saveCircuit(circuit, filename) {
    return this.request('/api/circuit/save', {
      method: 'POST',
      body: JSON.stringify({
        circuit,
        filename,
      }),
    });
  }

  /**
   * Load circuit from backend filesystem: POST /api/circuit/load
   */
  async loadCircuit(filename) {
    return this.request('/api/circuit/load', {
      method: 'POST',
      body: JSON.stringify({
        filename,
      }),
    });
  }

  /**
   * AI & Rule-based circuit health analysis: POST /api/circuit/analyze
   */
  async analyzeCircuit(circuit, useAi = false) {
    return this.request('/api/circuit/analyze', {
      method: 'POST',
      body: JSON.stringify({
        circuit,
        use_ai: useAi,
      }),
    });
  }

  /**
   * Optimize quantum circuit: POST /api/circuit/optimize
   */
  async optimizeCircuit(circuit) {
    return this.request('/api/circuit/optimize', {
      method: 'POST',
      body: JSON.stringify({
        circuit,
      }),
    });
  }

  /**
   * Export circuit code: POST /api/circuit/export
   */
  async exportCircuitCode(circuit, language = 'python', includeMeasurement = true) {
    return this.request('/api/circuit/export', {
      method: 'POST',
      body: JSON.stringify({
        circuit,
        language,
        include_measurement: includeMeasurement,
      }),
    });
  }
}

export const api = new QuantumSimAPI();
export default api;
