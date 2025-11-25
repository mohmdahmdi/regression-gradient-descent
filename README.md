# Linear Regression Implementation for House Price Prediction  
**Dataset**: `train.csv` from *House Prices: Advanced Regression Techniques* (Kaggle)

---

## Objective  
To estimate the relationship between selected numeric features and the target variable `SalePrice` using **ordinary least squares (OLS)** via **batch gradient descent**, implemented manually in NumPy without reliance on high-level libraries (e.g., scikit-learn).

---

## Methodology

### 1. Data Ingestion and Preprocessing  
- Input: CSV file loaded via `pandas.read_csv`.
- Numeric features extracted using `select_dtypes(include=['int64', 'float64'])`.
- Pearson correlation coefficients computed between all numeric features and `SalePrice`.
- Top four positively correlated features retained:
  - `OverallQual` (r = 0.791)
  - `GrLivArea` (r = 0.709)
  - `GarageCars` (r = 0.640)
  - `GarageArea` (r = 0.623)

### 2. Feature Matrix Construction  
- Submatrix `X_numeric` formed from the four selected features.
- Target vector `b_numeric` = `SalePrice`.
- Rows with any missing values in `X_numeric` or `b_numeric` removed via boolean masking.

### 3. Standardization  
- Each feature column standardized to zero mean and unit variance:
  \[
  X_{\text{norm}} = \frac{X - \mu}{\sigma}, \quad \sigma = \max(\sigma, \epsilon)
  \]
  (where \(\epsilon = 1\) prevents division by zero).
- Bias term (column of ones) prepended to form design matrix \(X \in \mathbb{R}^{n \times 5}\).

### 4. Optimization  
- Cost function: Mean Squared Error (MSE):
  \[
  J(\mathbf{w}) = \frac{1}{2m} \sum_{i=1}^{m} ( \mathbf{x}_i^\top \mathbf{w} - y_i )^2
  \]
- Gradient:
  \[
  \nabla J(\mathbf{w}) = \frac{1}{m} X^\top (X\mathbf{w} - \mathbf{y})
  \]
- Parameters:
  - Learning rate \(\alpha = 0.1\)
  - Iterations = 50
  - Initial weights: \(\mathbf{w}_0 \sim \mathcal{N}(0, 0.01^2)\)

---

## Results

### Final Parameters (after 50 iterations):
| Parameter | Value       |
|----------|-------------|
| \(w_0\) (bias)   | 179988.768742 |
| \(w_1\) (`OverallQual`) | 35623.258778 |
| \(w_2\) (`GrLivArea`)   | 26636.532854 |
| \(w_3\) (`GarageCars`)  | 9612.081353  |
| \(w_4\) (`GarageArea`)  | 8758.979872  |

### Performance Metric:
- **Mean Squared Error (MSE)**: 1,631,038,758.09  
  (Note: High MSE indicates poor fit—likely due to insufficient features, nonlinearity, or inadequate convergence.)

### Diagnostic Plot:
- Cost vs. iteration curve confirms partial convergence (see `plt.plot(cost_history)`).
- Univariate regression on `GrLivArea` visualized with fitted line (see final plot block).

---

## Limitations
1. **Model simplicity**: Linear model cannot capture interactions or nonlinearities (e.g., diminishing returns on `GrLivArea`).
2. **Feature selection**: Exclusion of categorical variables and engineered features limits predictive power.
3. **Convergence**: Only 50 iterations; cost function has not fully stabilized.
4. **No regularization**: Risk of overfitting not mitigated.

---

## Conclusion  
This implementation serves as a **pedagogical exercise** in manual gradient descent and linear regression fundamentals. It is **not recommended for production use**. For improved performance, consider:
- Feature engineering (e.g., polynomial terms, log transforms)
- Regularization (Ridge/Lasso)
- Full feature set with proper encoding
- Hyperparameter tuning (learning rate, iterations)

---

**Author**: Mohammad Ahmadi  
**Dependencies**: `pandas`, `numpy`, `matplotlib`  
**License**: None. Use at your own risk. Results are suboptimal by design.
