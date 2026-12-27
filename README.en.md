# Time Series Analysis & Simulation Web Platform

This project is an open-source, user-friendly web application designed for the interactive implementation, in-depth analysis, and accurate visualization of the mathematical and statistical concepts taught in the **Time Series Analysis** course. The scientific foundation of this platform relies on the official lecture notes of the Faculty of Mathematics, built upon the three-stage **Box–Jenkins methodology**, simulation of autoregressive and moving average stochastic processes, analysis of autocorrelation and partial autocorrelation functions (ACF/PACF), and differencing operators. The application is architected to provide interactive tools for testing statistical hypotheses for students, professors, and researchers, and is ready for official publication on the faculty website and open-source platforms.

> 🌐 **[نسخه فارسی (Persian Version)](./README.md)**

---

## 1. Introduction and Project Objectives

The primary goal of this web application is to create a visual and computational environment for a deeper understanding of time-dependent stochastic phenomena and to bridge the gap between theoretical lecture notes and practical implementation. Unlike cross-sectional data where observations are assumed to be independent, the temporal ordering and internal dependence of observations play a central role in time series analysis. This project implements the mathematical framework of stochastic processes as interactive web components and covers the following concepts:

### Autoregressive Moving Average (ARMA) and Integrated (ARIMA) Models

An $\mathrm{ARMA}(p,q)$ model combines two main components: an autoregressive part $\mathrm{AR}(p)$ capturing the dependence of the current value $X_t$ on its past $p$ observations, and a moving average part $\mathrm{MA}(q)$ capturing the dependence on $q$ past error terms. With white noise $Z_t \sim N(0, \sigma^2)$ and a polynomial trend $P(t)$, the integrated model $\mathrm{ARIMA}(p,d,q)$ is expressed as:

$$
X_t = \beta_1 X_{t-1} + \beta_2 X_{t-2} + \dots + \beta_p X_{t-p} + Z_t + \theta_1 Z_{t-1} + \theta_2 Z_{t-2} + \dots + \theta_q Z_{t-q} + P(t)
$$

where $d$ denotes the order of differencing required to achieve stationarity.

### Hierarchy Principle

Following the hierarchy principle in time series modeling from the lecture notes, if higher-order lags (such as $X_{t-p}$ in the $\mathrm{AR}$ part or $Z_{t-q}$ in the $\mathrm{MA}$ part) or higher-degree polynomial trend terms are included in the model, all lower-order lags and degrees ($X_{t-1}, \dots, X_{t-p+1}$) must also be retained and estimated.

### Differencing Operator and Trend Removal

To transform a non-stationary series into a stationary one, the differencing operator is applied:

* **Linear Trend ($P(t) = a + bt$):** Applying first-order differencing $Y_t = X_t - X_{t-1}$ removes the linear trend and leaves the constant $b$.
* **Quadratic Trend ($P(t) = a + bt + ct^2$):** Applying second-order differencing $W_t = Y_t - Y_{t-1} = X_t - 2X_{t-1} + X_{t-2}$ eliminates the trend and reduces it to the constant $2c$.

Initial detection of a linear trend is performed via linear regression slope estimation:

$$
\hat{b} = \frac{\sum_{t=1}^{n} (X_t - \bar{X})(t - \bar{t})}{\sum_{t=1}^{n} (t - \bar{t})^2}, \quad \hat{a} = \bar{X} - \hat{b}\bar{t}
$$

If $\hat{b} \approx 0$, the absence of a linear trend is confirmed.

### Three-Stage Box–Jenkins Modeling Strategy

The platform executes the standard model-building process in three operational steps:

1. **Model Identification:** Assessing stationarity, detecting trends, and selecting tentative orders $p$ and $q$ by examining the graphical patterns of ACF and PACF.
2. **Parameter Estimation via Conditional Least Squares (LSE):** Minimizing the sum of squared residuals using the loss function:

$$
\min_{\beta, \theta} L = \sum_{t=\max(p,q)+1}^{n} z_t^2 = \sum_{t=\max(p,q)+1}^{n} \left( X_t - \beta_1 X_{t-1} - \dots - \beta_p X_{t-p} - \theta_1 Z_{t-1} - \dots - \theta_q Z_{t-q} \right)^2
$$

For an $\mathrm{AR}(1)$ model $X_t = \beta_1 X_{t-1} + Z_t$, the closed-form conditional least squares estimator is:

$$
\hat{\beta}_1 = \frac{\sum_{t=2}^{n} X_t X_{t-1}}{\sum_{t=2}^{n} X_{t-1}^2}
$$

When the process has a non-zero mean $\mu$ ($E(X_t) = \mu$), the sample mean $\bar{X} = \frac{1}{n}\sum_{t=1}^n X_t$ is subtracted first ($Y_t = X_t - \bar{X}$), giving:

$$
\hat{\beta}_1 = \frac{\sum_{t=2}^{n} (X_t - \bar{X})(X_{t-1} - \bar{X})}{\sum_{t=2}^{n} (X_{t-1} - \bar{X})^2}
$$

3. **Model Diagnostics:** Inspecting residuals to verify white-noise behavior and checking stationarity (all roots of the $\mathrm{AR}$ characteristic polynomial lie outside the unit circle) and invertibility (all roots of the $\mathrm{MA}$ characteristic polynomial lie outside the unit circle).

### ACF and PACF Behavior Analysis

For stationary time series, the sample autocovariance is defined as $\hat{\gamma}_k = \frac{1}{n-1}\sum_{t=k+1}^{n} (X_t - \bar{X})(X_{t-k} - \bar{X})$ and the sample autocorrelation as $\hat{r}_k = \frac{\hat{\gamma}_k}{\hat{\gamma}_0}$. Analytical behaviors for fundamental models include:

* **$\mathrm{AR}(1)$:** Variance $\gamma_0 = \frac{\sigma^2}{1-\beta_1^2}$, autocovariance $\gamma_1 = \beta_1 \gamma_0$, autocorrelation $\rho_k = \beta_1^k$ with stationarity condition $\vert\beta_1\vert < 1$. The ACF decays exponentially or oscillates, while the PACF cuts off after lag $p = 1$.
* **$\mathrm{AR}(2)$:** Variance $\gamma_0 = \frac{(1-\beta_2)\sigma^2}{(1+\beta_2)((1-\beta_2)^2 - \beta_1^2)}$, $\gamma_1 = \frac{\beta_1}{1-\beta_2}\gamma_0$, and $\gamma_2 = \left(\frac{\beta_1^2}{1-\beta_2} + \beta_2\right)\gamma_0$ with stationarity conditions $\vert\beta_2\vert < 1$ and $\vert\beta_1\vert < 1 - \beta_2$. The PACF cuts off after lag $k = 2$.
* **$\mathrm{MA}(1)$:** Variance $\gamma_0 = (1+\theta_1^2)\sigma^2$, $\gamma_1 = \theta_1 \sigma^2$, $\rho_1 = \frac{\theta_1}{1+\theta_1^2}$, and $\rho_k = 0$ for $k \ge 2$. The ACF cuts off after lag $q = 1$, while the PACF decays exponentially.
* **$\mathrm{MA}(2)$:** Variance $\gamma_0 = (1+\theta_1^2+\theta_2^2)\sigma^2$, $\gamma_1 = \theta_1(1+\theta_2)\sigma^2$, $\gamma_2 = \theta_2 \sigma^2$, and $\rho_k = 0$ for $k \ge 3$. The ACF cuts off after lag $q = 2$.

---

## 2. Core Features of the Web Application

### Interactive Simulation Inputs

1. **Autoregressive ($\mathrm{AR}$) Settings:** Configure order $p$ and coefficients $(\beta_1, \dots, \beta_p)$ with real-time stationarity validation.
2. **Moving Average ($\mathrm{MA}$) Settings:** Configure order $q$ and coefficients $(\theta_1, \dots, \theta_q)$ with real-time invertibility validation.
3. **Trend Modeling:** Specify polynomial trend degree ($P(t) = a + bt + ct^2$) and coefficients.
4. **Differencing Operator:** Choose differencing order $d \in \{0, 1, 2\}$ to apply $d$-step differencing prior to plotting.
5. **Statistical Parameters:** Set process mean ($\mu$), white-noise variance ($\sigma^2$), and sample size ($n$).
6. **Burn-in Period:** Following the lecture notes algorithm, the simulator generates $n + 0.4n = 1.4n$ observations and discards the initial $0.4n$ transient values to eliminate startup effects.

### Visualization Engine

* **Time Series Plot:** Displays $X_t$ over time along with statistical bands ($\mu \pm \sigma, \mu \pm 2\sigma, \mu \pm 3\sigma$).
* **ACF Plot:** Computes and plots sample autocorrelations $\hat{r}_k$ across lags with significance bounds ($\pm \frac{1.96}{\sqrt{n}}$).
* **PACF Plot:** Displays direct partial correlations between $X_t$ and $X_{t-k}$ after removing intermediate lag effects to identify order $p$.

---

## 3. Repository Structure

```
timeseries/
├── docs/
│   ├── time-series-notes.pdf
│   └── box-jenkins-guidelines.md
├── frontend/
│   ├── assets/
│   ├── components/
│   │   ├── Controls.js
│   │   ├── PlotEngine.js
│   │   └── TheoreticalSummary.js
│   ├── index.html
│   └── app.js
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── arima_engine.py
│   │   ├── estimation.py
│   │   └── stats.py
│   └── main.py
├── tests/
│   ├── test_acf_pacf.py
│   ├── test_differencing.py
│   └── test_lse.py
├── .gitignore
├── LICENSE
├── README.md
├── README.en.md
└── requirements.txt
```

---

## 4. Installation, Usage, and Contribution Guidelines

### Local Setup

1. Clone the repository:
```bash
git clone https://github.com/Abolfazlmaki/timeseries.git
cd timeseries
```

2. Create and activate a Python virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the application:
```bash
python backend/main.py
```

### Teamwork Rules and Transparent Contribution Tracking

To maintain code quality and enable transparent grading of individual contributions by the course instructor:

* **Branching Strategy:** Direct commits to `main` are prohibited. All work must be done on dedicated branches:
  * New features: `feature/feature-name`
  * Bug fixes: `fix/bug-name`
  * Documentation: `docs/section-name`
* **Pull Requests:** Merging requires opening a Pull Request and approval from at least one teammate.
* **Commit Transparency:** Every team member must commit exclusively using their personal GitHub account. Reports from `Contributors`, `Insights`, `git log`, and `git shortlog` serve as official evidence of individual contributions.

---

## 5. Team Members and Responsibilities

| Full Name | Role | Responsibilities & Assigned Modules | Status |
| :--- | :--- | :--- | :--- |
| **Abolfazl Makiabadi** | Software Architecture Lead | LSE algorithm implementation & ARIMA computational engine | Not Started |
| **Zahra Khajeh Behjani** | Statistical Data Specialist | ACF/PACF calculations & differencing algorithms | Not Started |
| **Arash Safdarpour** | Frontend Developer | Interactive UI components & 2D chart rendering | Not Started |
| **Hossein Aslani** | QA & Documentation Engineer | Computational unit tests & project documentation | Not Started |