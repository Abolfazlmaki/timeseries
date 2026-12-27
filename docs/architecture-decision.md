# ADR-001: Technical Architecture, Tech Stack & API Contract

| Metadata | Value |
| :--- | :--- |
| **Document ID** | `ADR-001` |
| **Status** | Accepted (Locked for Milestone M1) |
| **Author** | Abolfazl Makiabadi (Software Architecture Lead) |
| **Project** | Time Series Analysis & Simulation Web Platform |
| **Repository** | `Abolfazlmaki/timeseries` |

---

## 1. Context & Architectural Goals

Before parallel development begins across the backend, statistical computation, frontend, and QA modules, the team must lock:
1. The exact **technology stack** (backend framework, numerical libraries, frontend charting, and testing tools).
2. The **internal Python module interfaces** so statistical logic and unit tests can be developed independently.
3. The **REST API JSON contract** so the frontend can build and test all interactive UI components using mock data without waiting for backend completion.
4. The **mathematical and sign conventions** derived from the Faculty of Mathematics lecture notes to prevent implementation discrepancies across modules.

---

## 2. Technology Stack Decisions

| Layer | Selected Technology | Rationale |
| :--- | :--- | :--- |
| **Backend Web Framework** | **FastAPI** + **Uvicorn** | Lightweight, high-performance Python framework with automatic OpenAPI/Swagger documentation (`/docs`), native Pydantic schema validation, and seamless static file serving. |
| **Data Validation** | **Pydantic v2** | Enforces strict input constraints (orders $p, q$, differencing $d \in \{0, 1, 2\}$, sample size bounds, and hierarchy rules) before any numerical computation runs. |
| **Numerical Computing** | **NumPy** & **SciPy** | Vectorized array operations, polynomial root-finding (`np.roots`) for stationarity/invertibility checks, and numerical optimization (`scipy.optimize.least_squares`) for general Conditional LSE. |
| **Frontend Architecture** | **Vanilla JS (ES6 Modules)** + **HTML5/CSS3** | Matches the repository's zero-build structure (`index.html`, `app.js`, `components/*.js`), keeping local setup to a single Python command with no Node.js toolchain required. |
| **2D Visualization** | **Plotly.js** (via CDN / local asset) | Purpose-built for scientific and statistical plots: interactive zoom/pan/hover, PNG export for academic reports, stem/bar plots for ACF/PACF, and shaded $\mu \pm k\sigma$ statistical bands. |
| **Math Rendering** | **KaTeX** (via CDN) | Fast, lightweight rendering of LaTeX equations ($\mathrm{ARIMA}(p,d,q)$, $\gamma_k$, $\rho_k$, and LSE formulas) inside `TheoreticalSummary.js`. |
| **Testing Framework** | **pytest** + **httpx** | Standard Python unit testing framework with FastAPI `TestClient` integration for end-to-end API verification. |

### First-Principles Implementation Rule
Because this platform is an academic software deliverable grounded in the **Time Series Analysis** lecture notes, all core computational algorithms (ARIMA simulation, burn-in handling, differencing, linear trend detection, sample ACF/PACF, theoretical moments, and Conditional LSE) **must be implemented explicitly using NumPy and SciPy**. Delegating core modeling or estimation to black-box wrappers (such as `statsmodels.tsa.arima`) is **prohibited** in production modules (`backend/app/`).

---

## 3. System Architecture & Serving Model

To satisfy the single-command startup specified in `README.md` (`python backend/main.py`), FastAPI serves both the REST API under `/api/v1/*` and the static frontend files from `frontend/` on the same origin (`http://127.0.0.1:8000`), eliminating cross-origin (CORS) configuration issues in local and faculty deployments.

```text
+-------------------------------------------------------------------+
|                     Browser (frontend/)                           |
|  index.html -> app.js                                             |
|    ├── components/Controls.js          (Inputs & Live Validation) |
|    ├── components/PlotEngine.js        (Plotly: Xt, ACF, PACF)    |
|    └── components/TheoreticalSummary.js (KaTeX & Box-Jenkins)     |
+---------------------------------+---------------------------------+
                                  | HTTP / JSON (/api/v1/*)
                                  v
+-------------------------------------------------------------------+
|              FastAPI Application (backend/main.py)                |
|  - Pydantic Request/Response Validation                           |
|  - Static Files Mount (/) -> frontend/                            |
+---------------+-------------------+-------------------+-----------+
                |                   |                   |
                v                   v                   v
  +------------------+   +--------------------+   +------------------+
  | arima_engine.py  |   |     stats.py       |   |  estimation.py   |
  | (Abolfazl)       |   |     (Zahra)        |   |   (Abolfazl)     |
  | - Simulation     |   | - Differencing     |   | - Conditional LSE|
  | - Burn-in (0.4n) |   | - Linear Trend OLS |   | - AR(1) Closed   |
  | - Stationarity   |   | - Sample ACF/PACF  |   | - Residuals      |
  | - Invertibility  |   | - Theoretical AR/MA|   | - Diagnostics    |
  +------------------+   +--------------------+   +------------------+
```

---

## 4. Mathematical & Algorithmic Conventions (Non-Negotiable)

All team members must strictly follow these conventions so backend modules, UI formulas, and unit tests agree to machine precision:

1. **Model Sign Convention:**
   $$X_t = \mu_{\text{const}} + \sum_{i=1}^{p} \beta_i X_{t-i} + Z_t + \sum_{j=1}^{q} \theta_j Z_{t-j} + P(t), \quad Z_t \sim \mathcal{N}(0, \sigma^2)$$
   * **AR characteristic polynomial:** $\Phi(z) = 1 - \beta_1 z - \beta_2 z^2 - \dots - \beta_p z^p$.
     * For `np.roots`, pass coefficients in descending degree order: `[-beta_p, ..., -beta_1, 1.0]`.
     * **Stationarity condition:** all complex roots satisfy $\vert{}z\vert{} > 1$ (analytical equivalents for $\mathrm{AR}(1)$: $\vert{}\beta_1\vert{} < 1$; for $\mathrm{AR}(2)$: $\vert{}\beta_2\vert{} < 1$ and $\vert{}\beta_1\vert{} < 1 - \beta_2$).
   * **MA characteristic polynomial:** $\Theta(z) = 1 + \theta_1 z + \theta_2 z^2 + \dots + \theta_q z^q$.
     * For `np.roots`, pass coefficients in descending degree order: `[theta_q, ..., theta_1, 1.0]`.
     * **Invertibility condition:** all complex roots satisfy $\vert{}z\vert{} > 1$.

2. **Hierarchy Principle:**
   * If order $p > 0$ (or $q > 0$), the coefficient array must contain all $p$ (or $q$) terms from lag $1$ to $p$ (or $q$).
   * For polynomial trend $P(t) = a + bt + ct^2$, a degree-2 trend requires all coefficients $(a, b, c)$ to be explicitly represented (even if a lower term is numerically `0.0` in simulation, estimation retains all lower-order terms).

3. **Burn-in Period:**
   * Compute `burn_in = int(round(0.4 * n))` and simulate `total_steps = n + burn_in`.
   * Discard the first `burn_in` transient observations and return the final `n` values.
   * All simulation functions must accept an optional `seed: int | None = None` parameter using `np.random.default_rng(seed)` to guarantee reproducible unit tests.

4. **Differencing & Linear Trend Detection:**
   * Time index is 1-based: $t \in \{1, 2, \dots, n\}$.
   * First difference ($d=1$): $Y_t = X_t - X_{t-1}$ (output length $n - 1$).
   * Second difference ($d=2$): $W_t = Y_t - Y_{t-1} = X_t - 2X_{t-1} + X_{t-2}$ (output length $n - 2$).
   * Linear trend OLS: $\hat{b} = \frac{\sum (X_t - \bar{X})(t - \bar{t})}{\sum (t - \bar{t})^2}$, $\hat{a} = \bar{X} - \hat{b}\bar{t}$.

5. **Sample Autocovariance, ACF & PACF:**
   * Sample autocovariance uses denominator $n - 1$ per the lecture notes:
     $$\hat{\gamma}_k = \frac{1}{n - 1} \sum_{t=k+1}^{n} (X_t - \bar{X})(X_{t-k} - \bar{X}), \quad \hat{r}_k = \frac{\hat{\gamma}_k}{\hat{\gamma}_0}$$
   * Significance confidence bounds for ACF and PACF: $\pm \frac{1.96}{\sqrt{n}}$.
   * Default `max_lag = min(20, n // 4)`.

6. **Conditional Least Squares (LSE):**
   * Objective function: $L(\beta, \theta) = \sum_{t=\max(p,q)+1}^{n} z_t^2$.
   * For $\mathrm{AR}(1)$, provide the exact closed-form estimator for both zero-mean and demeaned ($Y_t = X_t - \bar{X}$) processes.

---

## 5. Internal Python Module Contracts

These function signatures define the contract between backend developers and QA (`tests/`). Do not rename parameters without updating this document and notifying the team via PR.

### `backend/app/arima_engine.py` (Owner: Abolfazl Makiabadi)
```python
def check_stationarity(ar_coeffs: list[float]) -> dict:
    """Returns {'is_stationary': bool, 'roots': list[dict], 'min_modulus': float | None}."""

def check_invertibility(ma_coeffs: list[float]) -> dict:
    """Returns {'is_invertible': bool, 'roots': list[dict], 'min_modulus': float | None}."""

def simulate_arima(
    ar_coeffs: list[float],
    ma_coeffs: list[float],
    n: int,
    mean: float = 0.0,
    noise_variance: float = 1.0,
    trend_coeffs: list[float] | None = None,  # [a], [a, b], or [a, b, c]
    seed: int | None = None,
) -> dict:
    """Simulates series with 0.4n burn-in. Returns {'series': list[float], 'burn_in': int, 'time_index': list[int]}."""
```

### `backend/app/stats.py` (Owner: Zahra Khajeh Behjani)
```python
def apply_differencing(series: list[float], d: int = 0) -> list[float]:
    """Applies d-order differencing for d in {0, 1, 2}."""

def detect_linear_trend(series: list[float], threshold: float = 1e-2) -> dict:
    """Returns {'slope': float, 'intercept': float, 'has_linear_trend': bool}."""

def compute_acf(series: list[float], max_lag: int) -> dict:
    """Returns {'lags': list[int], 'autocovariance': list[float], 'acf': list[float], 'confidence_bound': float}."""

def compute_pacf(series: list[float], max_lag: int) -> dict:
    """Returns {'lags': list[int], 'pacf': list[float], 'confidence_bound': float}."""

def compute_theoretical_properties(
    ar_coeffs: list[float],
    ma_coeffs: list[float],
    noise_variance: float,
    max_lag: int,
) -> dict | None:
    """Computes analytical gamma_0, gamma_1, gamma_2, and rho_k for AR(1), AR(2), MA(1), MA(2)."""
```

### `backend/app/estimation.py` (Owner: Abolfazl Makiabadi)
```python
def estimate_ar1_closed_form(series: list[float], zero_mean: bool = False) -> dict:
    """Closed-form Conditional LSE for AR(1). Returns {'beta_1': float, 'sample_mean': float, 'residuals': list[float]}."""

def estimate_conditional_lse(series: list[float], p: int, q: int, demean: bool = True) -> dict:
    """General Conditional LSE minimizing sum(z_t^2). Returns estimated coeffs, loss, residuals, and diagnostics."""
```

---

## 6. REST API Contract (`/api/v1`)

All endpoints accept and return `application/json` with UTF-8 encoding.

### 6.1 Health Check
* **`GET /api/v1/health`**
* **Response (`200 OK`):**
```json
{
  "status": "ok",
  "version": "1.0.0"
}
```

### 6.2 Real-Time Parameter Validation (Used by `Controls.js`)
* **`POST /api/v1/validate`**
* **Request:**
```json
{
  "ar_coeffs": [0.7, -0.2],
  "ma_coeffs": [0.4]
}
```
* **Response (`200 OK`):**
```json
{
  "stationarity": {
    "is_stationary": true,
    "min_modulus": 1.6903,
    "message": "All AR characteristic roots lie outside the unit circle."
  },
  "invertibility": {
    "is_invertible": true,
    "min_modulus": 2.5,
    "message": "All MA characteristic roots lie outside the unit circle."
  }
}
```

### 6.3 Full Simulation & Statistical Analysis (Used by `PlotEngine.js` & `TheoreticalSummary.js`)
* **`POST /api/v1/simulate`**
* **Request:**
```json
{
  "ar_coeffs": [0.6],
  "ma_coeffs": [],
  "trend_coeffs": [0.0, 0.0, 0.0],
  "differencing_order": 0,
  "mean": 0.0,
  "noise_variance": 1.0,
  "n": 200,
  "max_lag": 20,
  "seed": 42,
  "run_lse": true
}
```
* **Response (`200 OK`):**
```json
{
  "meta": {
    "n": 200,
    "burn_in_discarded": 80,
    "differencing_order": 0,
    "seed": 42
  },
  "validation": {
    "is_stationary": true,
    "is_invertible": true
  },
  "series": {
    "time_index": [1, 2, 3],
    "raw_values": [0.12, 0.45, -0.18],
    "processed_values": [0.12, 0.45, -0.18],
    "bands": {
      "mean": 0.03,
      "std": 1.24,
      "sigma_1": [-1.21, 1.27],
      "sigma_2": [-2.45, 2.51],
      "sigma_3": [-3.69, 3.75]
    }
  },
  "trend_analysis": {
    "slope": 0.0004,
    "intercept": 0.01,
    "has_linear_trend": false
  },
  "acf": {
    "lags": [0, 1, 2],
    "values": [1.0, 0.58, 0.34],
    "confidence_bound": 0.1386
  },
  "pacf": {
    "lags": [0, 1, 2],
    "values": [1.0, 0.58, -0.02],
    "confidence_bound": 0.1386
  },
  "theoretical": {
    "model_type": "AR(1)",
    "gamma_0": 1.5625,
    "gamma_1": 0.9375,
    "gamma_2": 0.5625,
    "acf": [1.0, 0.6, 0.36]
  },
  "estimation": {
    "method": "Conditional LSE",
    "ar_hat": [0.584],
    "ma_hat": [],
    "loss_sse": 194.2,
    "residual_variance": 0.976
  }
}
```

### 6.4 Standalone Parameter Estimation (Box-Jenkins Stage 2 & 3)
* **`POST /api/v1/estimate`**
* **Request:**
```json
{
  "series": [0.12, 0.45, -0.18],
  "p": 1,
  "q": 0,
  "demean": true
}
```
* **Response (`200 OK`):** Returns estimated coefficients (`ar_hat`, `ma_hat`), `loss_sse`, `residuals`, residual ACF, and estimated stationarity/invertibility flags.

### 6.5 Standard Error Format (`400` / `422`)
```json
{
  "error": {
    "code": "INVALID_PARAMETERS",
    "message": "Differencing order 'd' must be one of {0, 1, 2}.",
    "details": { "field": "differencing_order" }
  }
}
```

---

## 7. Verification & Ownership Matrix

| Module | Owner | Required Test File | Acceptance Baseline |
| :--- | :--- | :--- | :--- |
| `backend/app/arima_engine.py` | Abolfazl Makiabadi | `tests/test_lse.py` | Burn-in length, root checks, reproducible seed |
| `backend/app/estimation.py` | Abolfazl Makiabadi | `tests/test_lse.py` | Closed-form $\mathrm{AR}(1)$ exact match (zero & non-zero mean) |
| `backend/app/stats.py` | Zahra Khajeh Behjani | `tests/test_differencing.py`, `tests/test_acf_pacf.py` | Exact trend removal ($b$, $2c$) and ACF/PACF cutoff patterns |
| `frontend/components/*.js` | Arash Safdarpour | Manual + Swagger UI | Renders all 3 Plotly charts and live validation alerts |
| `docs/` & `tests/` | Hossein Aslani | All `pytest` suites | `pytest` passes with 0 failures prior to Milestone M4 |
