# Machine Learning – Logistic Regression, Bayes & EM – Assignment 4

## Assignment Overview

This assignment covers fundamental machine learning algorithms for classification and unsupervised learning:
1. **Logistic Regression** – Gradient descent optimization for binary classification
2. **Bayes Classifier** – Probabilistic classification using Bayesian inference
3. **EM (Expectation-Maximization)** – Unsupervised learning for clustering and parameter estimation

### Learning Objectives
- Implement logistic regression with custom gradient descent
- Understand probabilistic classifiers and Bayes' theorem
- Apply the EM algorithm for clustering and density estimation
- Perform cross-validation and evaluate classifier performance
- Work with real datasets and handle practical ML challenges

---

## Datasets

### Training Set
- **File:** `training_set.csv`
- **Features:** Multiple numerical features
- **Target:** Binary classification labels
- **Usage:** Training and validation with k-fold cross-validation

### Test Set
- **File:** `test_set.csv`
- **Features:** Same features as training set
- **Usage:** Final evaluation of trained models

---

## Part 1: Logistic Regression with Gradient Descent

### Theory
Logistic Regression is a linear classifier that models the probability of binary classification:

$$P(y=1|x) = \sigma(\theta^T x) = \frac{1}{1 + e^{-\theta^T x}}$$

where $\sigma$ is the sigmoid function and $\theta$ are the learned parameters.

### Loss Function (Cross-Entropy)
$$J(\theta) = -\frac{1}{m} \sum_{i=1}^{m} [y_i \log(\hat{y}_i) + (1-y_i) \log(1-\hat{y}_i)]$$

### Gradient Descent Update
$$\theta := \theta - \eta \cdot \frac{1}{m} X^T(\hat{y} - y)$$

where:
- $\eta$ is the learning rate
- $m$ is the number of training examples
- $\hat{y} = \sigma(X\theta)$ are predictions

### Implementation: `LogisticRegressionGD`

**Key Methods:**
- `fit(X, y)` – Learn parameters using gradient descent
- `predict(X)` – Make predictions on new data
- `sigmoid(z)` – Sigmoid activation function

**Hyperparameters:**
- `eta` (learning rate): Controls step size, default 0.00005
- `n_iter` (max iterations): Upper limit on training iterations
- `eps` (convergence threshold): Stop when loss change < eps
- `random_state` (seed): For reproducible weight initialization

**Convergence Criterion:**
Stop when: $|J_{t-1} - J_t| < \epsilon$ or iterations reach `n_iter`

**Features:**
- History tracking: `self.Js` (costs), `self.thetas` (parameters)
- Numerical stability: Small epsilon added to log to avoid $\log(0)$

---

## Part 2: Bayes Classifier

### Theory
The Bayes Classifier uses Bayes' theorem to compute posterior probability:

$$P(y|x) = \frac{P(x|y) P(y)}{P(x)}$$

**Key Assumptions:**
- Features are conditionally independent given the class (Naive Bayes)
- Gaussian distribution for continuous features: $P(x_j|y) = \mathcal{N}(\mu_{jy}, \sigma_{jy}^2)$

### Learning Phase
**Estimate class priors:** $P(y) = \frac{N_y}{N}$

**Estimate feature distributions per class:**
- Mean: $\mu_{jy} = \frac{1}{N_y} \sum_{i: y_i=y} x_{ij}$
- Variance: $\sigma_{jy}^2 = \frac{1}{N_y} \sum_{i: y_i=y} (x_{ij} - \mu_{jy})^2$

### Prediction Phase
For new sample $x$:
$$\hat{y} = \arg\max_y P(y) \prod_{j=1}^{d} P(x_j|y)$$

**Log-domain computation** for numerical stability:
$$\hat{y} = \arg\max_y [\log P(y) + \sum_{j=1}^{d} \log P(x_j|y)]$$

### Gaussian Likelihood
$$P(x_j|y) = \frac{1}{\sqrt{2\pi\sigma_{jy}^2}} \exp\left(-\frac{(x_j-\mu_{jy})^2}{2\sigma_{jy}^2}\right)$$

---

## Part 3: EM Algorithm (Expectation-Maximization)

### Overview
The EM algorithm is used for:
- **Clustering** with probabilistic models (GMM – Gaussian Mixture Models)
- **Parameter estimation** from incomplete/missing data
- **Unsupervised learning** without labels

### Theory

**Latent Variable Model:**
$$P(x) = \sum_{z} P(x|z) P(z)$$

where $z$ are latent (hidden) cluster assignments.

### E-Step (Expectation)
Compute posterior probabilities (responsibilities):
$$\gamma_{iz} = P(z_i | x_i, \theta) = \frac{P(x_i|z_i, \theta) P(z_i|\theta)}{\sum_{k} P(x_i|z_k, \theta) P(z_k|\theta)}$$

### M-Step (Maximization)
Update parameters to maximize expected log-likelihood:

**For GMM:**
- **Cluster weights:** $\pi_k = \frac{1}{N} \sum_{i=1}^{N} \gamma_{ik}$
- **Cluster means:** $\mu_k = \frac{\sum_{i=1}^{N} \gamma_{ik} x_i}{\sum_{i=1}^{N} \gamma_{ik}}$
- **Covariances:** $\Sigma_k = \frac{\sum_{i=1}^{N} \gamma_{ik} (x_i - \mu_k)(x_i - \mu_k)^T}{\sum_{i=1}^{N} \gamma_{ik}}$

### Convergence
Stop when log-likelihood change < threshold or max iterations reached:
$$|L_t - L_{t-1}| < \epsilon$$

where $L_t = \sum_{i=1}^{N} \log P(x_i|\theta_t)$

### Applications
- Clustering without labeled data
- Missing value imputation
- Semi-supervised learning
- Density estimation

---

## Model Evaluation

### Cross-Validation

**k-Fold Cross-Validation Procedure:**
1. Shuffle data
2. Split into k folds
3. For each fold:
   - Test on fold $i$
   - Train on remaining $k-1$ folds
4. Aggregate metrics (accuracy, precision, recall, F1)

**Implementation:** `cross_validation(X, y, folds, algo, random_state)`

**Metrics Computed:**
- **Accuracy:** $\frac{\text{Correct Predictions}}{\text{Total Predictions}}$
- **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ (false alarm rate)
- **Recall:** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ (detection rate)
- **F1-Score:** $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$

---

## File Structure

```
ml-and-data-analysis-hw4/
├── hw4.py                    # Implementation (LogisticRegressionGD, Bayes, EM)
├── hw4.ipynb                 # Jupyter notebook with exercises
├── training_set.csv          # Training data
├── test_set.csv              # Test data
└── README.md                 # This file
```

### Key Functions in `hw4.py`

| Function | Purpose |
|----------|---------|
| `LogisticRegressionGD` | Logistic regression classifier |
| `.fit(X, y)` | Train logistic regression |
| `.predict(X)` | Make predictions |
| `BayesGaussianClassifier` | Naive Bayes with Gaussian features |
| `.fit(X, y)` | Learn class distributions |
| `.predict(X)` | Predict using Bayes rule |
| `ExpectationMaximization` | GMM clustering |
| `.fit(X)` | Train EM for clustering |
| `cross_validation()` | k-fold cross-validation |

---

## Implementation Notes

### Key Challenges

1. **Numerical Stability**
   - Add small epsilon ($10^{-8}$) to avoid $\log(0)$
   - Use log-domain computations for probabilities
   - Prevent overflow in exponentials

2. **Efficiency**
   - Vectorize all operations (avoid loops)
   - Pre-compute Gram matrices and bias terms
   - Use efficient matrix operations (numpy)

3. **Convergence**
   - Monitor loss/likelihood trajectory
   - Set appropriate learning rates
   - Handle edge cases (zero variance, empty clusters)

### Vectorization Examples

**Logistic Regression Prediction (vectorized):**
```python
bias = np.hstack((np.ones((m, 1)), X))
preds = (sigmoid(bias @ theta) >= 0.5).astype(int)
```

**Gradient Computation (vectorized):**
```python
gradient = (1/m) * bias.T @ (predictions - y)
theta -= eta * gradient
```

**Gaussian Likelihood (vectorized):**
```python
likelihood = np.exp(-0.5 * ((X - mean)**2 / variance))
```

---

## Hyperparameter Tuning

### Logistic Regression
- **Learning Rate (`eta`):** Too high → divergence; too low → slow convergence
  - Recommended: 1e-5 to 1e-3
- **Max Iterations (`n_iter`):** Balance between accuracy and training time
  - Recommended: 1000 to 100,000
- **Convergence Threshold (`eps`):** Lower → more precise, slower
  - Recommended: 1e-6 to 1e-4

### EM Algorithm
- **Number of Clusters (`k`):** Often known in advance or determined by domain
- **Covariance Type:** 
  - Full covariance (most flexible, more parameters)
  - Diagonal covariance (faster, assumes feature independence)
  - Spherical (simplest, fastest)
- **Initialization:** Random or k-means++ for better starting point

---

## Results

### Expected Performance

**Logistic Regression:**
- Training Accuracy: 85-95%
- Validation Accuracy (5-fold CV): 82-92%
- Convergence: Typically within 5000-20000 iterations

**Bayes Classifier:**
- Training Accuracy: 80-90%
- Validation Accuracy: 78-88%
- Faster inference than logistic regression

**EM Clustering:**
- Quality depends on data separability and true number of clusters
- Purity metric: Percentage of correctly clustered samples

---

## Setup & Usage

### Prerequisites
- Python 3.7+
- NumPy 1.15.4+
- Pandas
- Matplotlib (for visualization)

### Installation

```bash
# Clone repository
git clone https://github.com/TalHibner/ml-and-data-analysis-hw4.git
cd ml-and-data-analysis-hw4

# Install dependencies
pip install numpy pandas matplotlib

# Run notebook
jupyter notebook hw4.ipynb
```

### Running the Assignment

```python
# In hw4.ipynb:
from hw4 import LogisticRegressionGD, BayesGaussianClassifier, ExpectationMaximization
import numpy as np

# Load data
X_train = np.loadtxt('training_set.csv', delimiter=',')
y_train = X_train[:, -1].astype(int)
X_train = X_train[:, :-1]

# Train logistic regression
lr = LogisticRegressionGD(eta=0.00005, n_iter=10000, eps=1e-6)
lr.fit(X_train, y_train)

# Predict
predictions = lr.predict(X_train)

# Cross-validation
from hw4 import cross_validation
metrics = cross_validation(X_train, y_train, folds=5, algo=lr)
```

---

## Key Concepts Summary

### Logistic Regression
- **Type:** Supervised, linear, probabilistic classifier
- **Loss:** Cross-entropy
- **Optimization:** Gradient descent
- **Interpretability:** High (linear decision boundary)

### Bayes Classifier
- **Type:** Supervised, probabilistic classifier
- **Assumption:** Conditional independence (Naive Bayes)
- **Distribution:** Gaussian for continuous features
- **Advantages:** Simple, works well with small datasets

### EM Algorithm
- **Type:** Unsupervised, iterative optimization
- **Model:** Mixture of Gaussians (GMM)
- **Application:** Clustering, parameter estimation
- **Guarantees:** Monotonic increase in likelihood

---

## Authors

- **Hibner, Tal** (ID: 026548446)
- **Shifman, Nir** (ID: 342681004)

---

## References

1. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*
2. Murphy, K. P. (2012). *Machine Learning: A Probabilistic Perspective*
3. Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). "Maximum Likelihood from Incomplete Data via the EM Algorithm"
4. Scikit-learn Documentation: https://scikit-learn.org/

---

## Notes

- All code must be **vectorized** (no unnecessary loops)
- Use only NumPy, Pandas, and Python standard library
- Ensure all code runs without errors
- Add tests to validate your implementations
- Handle numerical stability (log-domain, epsilon additions)
