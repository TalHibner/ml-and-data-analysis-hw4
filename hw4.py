import numpy as np
import copy

class LogisticRegressionGD(object):
    """
    Logistic Regression Classifier using gradient descent.

    Parameters
    ------------
    eta : float
      Learning rate (between 0.0 and 1.0)
    n_iter : int
      Passes over the training dataset.
    eps : float
      minimal change in the cost to declare convergence
    random_state : int
      Random number generator seed for random weight
      initialization.
    """

    def __init__(self, eta=0.00005, n_iter=10000, eps=0.000001, random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.eps = eps
        self.random_state = random_state

        # model parameters
        self.theta = None

        # iterations history
        self.Js = []
        self.thetas = []

    def sigmoid(self, z):
            return 1 / ( 1 + np.exp(-z))
    
    def fit(self, X, y):
        """
        Fit training data (the learning phase).
        Update the theta vector in each iteration using gradient descent.
        Store the theta vector in self.thetas.
        Stop the function when the difference between the previous cost and the current is less than eps
        or when you reach n_iter.
        The learned parameters must be saved in self.theta.
        This function has no return value.

        Parameters
        ----------
        X : {array-like}, shape = [n_examples, n_features]
          Training vectors, where n_examples is the number of examples and
          n_features is the number of features.
        y : array-like, shape = [n_examples]
          Target values.

        """
        
        def cost_function(m, s, y):
          return np.sum(-y*np.log(s + 1e-8) - (1 - y) * np.log(1 - s + 1e-8)) / m

        # set random seed
        np.random.seed(self.random_state)
        m, n = X.shape # m is the number of training examples, n is the number of features
        bias = np.hstack((np.ones((m,1)),X))
        self.theta = np.random.randn(n + 1) # our currents thetas
        self.thetas.append(self.theta)
        for idx in range(self.n_iter):
            z = bias @ self.theta.T 
            h = self.sigmoid(z)

            cost = cost_function(m, h, y)
            self.Js.append(cost)

            gradient = (1/m) * bias.T @ (h-y)

            self.theta -= self.eta*gradient

            if len(self.Js) > 1 and abs(self.Js[-2] - self.Js[-1]) < self.eps:
              break
            self.thetas.append(self.theta.copy())
        

    def predict(self, X):
        """
        Return the predicted class labels for a given instance.
        Parameters
        ----------
        X : {array-like}, shape = [n_examples, n_features]
        """
        m = X.shape[0]
        bias = np.hstack((np.ones((m,1)),X))
        preds = (self.sigmoid(bias @ self.theta)>=0.5).astype(int)
        return preds

def cross_validation(X, y, folds, algo, random_state):
    """
    This function performs cross validation as seen in class.

    1. shuffle the data and creates folds
    2. train the model on each fold
    3. calculate aggregated metrics

    Parameters
    ----------
    X : {array-like}, shape = [n_examples, n_features]
      Training vectors, where n_examples is the number of examples and
      n_features is the number of features.
    y : array-like, shape = [n_examples]
      Target values.
    folds : number of folds (int)
    algo : an object of the classification algorithm
    random_state : int
      Random number generator seed for random weight
      initialization.

    Returns the cross validation accuracy.
    """

    m = X.shape[0]
    rng = np.random.default_rng(random_state)
    shuffled_idx =rng.permutation(m) # shuffles the indices of X

    f_idx = np.array_split(shuffled_idx,folds)

    fold_acc = []
    
    for i in range(folds):
        model = copy.deepcopy(algo)
        #model = algo
        
        test_set = f_idx[i]
        train_set = np.concatenate([f_idx[j] for j in range(folds) if j != i])

        model.fit(X[train_set],y[train_set])
        
        pred = model.predict(X[test_set])
        
        acc = np.mean(pred == y[test_set])
        fold_acc.append(acc)
    
    cv_accuracy = np.mean(fold_acc)
    
    return cv_accuracy

def norm_pdf(data, mu, sigma):
    """
    Calculate normal density function for a given data,
    mean and standard deviation.
 
    Input:
    - x: A value we want to compute the distribution for.
    - mu: The mean value of the distribution.
    - sigma:  The standard deviation of the distribution.
 
    Returns the normal distribution pdf according to the given mu and sigma for the given x.    
    """
    constant = 1 / (np.sqrt(2 * np.pi) * sigma)
    p = constant * np.exp(-(data - mu)**2 / (2* sigma **2))
    return p

class EM(object):
    """
    Naive Bayes Classifier using Gauusian Mixture Model (EM) for calculating the likelihood.

    Parameters
    ------------
    k : int
      Number of gaussians in each dimension
    n_iter : int
      Passes over the training dataset in the EM proccess
    eps: float
      minimal change in the cost to declare convergence
    random_state : int
      Random number generator seed for random params initialization.
    """

    def __init__(self, k=1, n_iter=1000, eps=0.01, random_state=1991):
        self.k = k
        self.n_iter = n_iter
        self.eps = eps
        self.random_state = random_state

        np.random.seed(self.random_state)

        self.responsibilities = None
        self.weights = None
        self.mus = None
        self.sigmas = None
        self.costs = None

    # initial guesses for parameters
    def init_params(self, data):
        """
        Initialize distribution params
        """
        data = data.flatten()
        n = data.shape[0]

        self.weights = np.ones(self.k) / self.k

        self.mus = np.random.choice(data, self.k, replace=(self.k > n))

        sigma = np.std(data)
        if sigma == 0:
            sigma = 1e-6
        self.sigmas = np.full(self.k, sigma)

        self.responsibilities = np.zeros((n, self.k))
        
        self.costs = []

    def expectation(self, data):
        """
        E step - This function should calculate and update the responsibilities
        """
        data = data.flatten()
        resp = np.zeros((data.shape[0], self.k))
        for i in range(self.k):
          likelihoods = norm_pdf(data, self.mus[i], self.sigmas[i])
          prior = likelihoods * self.weights[i]
          resp[:, i] += prior
        normalized = resp / (np.sum(resp, axis=1, keepdims=True) + 1e-15)
        self.responsibilities = normalized
        

    def maximization(self, data):
        """
        M step - This function should calculate and update the distribution params
        """
        data = data.flatten()
        n = data.shape[0]
        #sum_resp = np.sum(self.responsibilities)
        for idx in range(self.k):
            responsibility = self.responsibilities[:,idx]
            sum_resp = np.sum(responsibility)

            self.weights[idx] = sum_resp / n
            mean = np.sum(data * responsibility) / sum_resp
            self.mus[idx] = mean
            self.sigmas[idx] = np.sqrt(np.sum((data - mean)**2 * responsibility) / sum_resp )


    def compute_cost(self,data):
      data = data.flatten()
      probs = np.zeros(data.shape[0])
      for i in range(self.k):
          probs += norm_pdf(data,self.mus[i], self.sigmas[i]) * self.weights[i]
      sum_log_likelihood = np.sum(np.log(probs + 1e-6))
      return -sum_log_likelihood

    def fit(self, data):
        """
        Fit training data (the learning phase).
        Use init_params and then expectation and maximization function in order to find params
        for the distribution.
        Store the params in attributes of the EM object.
        Stop the function when the difference between the previous cost and the current is less than eps
        or when you reach n_iter.
        """
        data = data.flatten()
        self.init_params(data)

        for i in range(self.n_iter):
            self.expectation(data)
            self.maximization(data)
            cost = self.compute_cost(data)
            self.costs.append(cost)

            if len(self.costs) > 1 and abs(self.costs[-2] - self.costs[-1]) < self.eps:
                break 

    def get_dist_params(self):
        return self.weights, self.mus, self.sigmas

def gmm_pdf(data, weights, mus, sigmas):
    """
    Calculate gmm desnity function for a given data,
    mean and standrad deviation.
 
    Input:
    - data: A value we want to compute the distribution for.
    - weights: The weights for the GMM
    - mus: The mean values of the GMM.
    - sigmas:  The standard deviation of the GMM.
 
    Returns the GMM distribution pdf according to the given mus, sigmas and weights
    for the given data.    
    """
    pdf = np.zeros_like(data, dtype=float)
    for i in range(len(weights)):
        pdf = pdf + weights[i] * norm_pdf(data, mus[i], sigmas[i])
    return pdf

class NaiveBayesGaussian(object):
    """
    Naive Bayes Classifier using Gaussian Mixture Model (EM) for calculating the likelihood.

    Parameters
    ------------
    k : int
      Number of gaussians in each dimension
    random_state : int
      Random number generator seed for random params initialization.
    """

    def __init__(self, k=1, random_state=1991):
        self.k = k
        self.random_state = random_state
        self.prior = None

    def fit(self, X, y):
        """
        Fit training data.

        Parameters
        ----------
        X : array-like, shape = [n_examples, n_features]
          Training vectors, where n_examples is the number of examples and
          n_features is the number of features.
        y : array-like, shape = [n_examples]
          Target values.
        """
        self.classes = np.unique(y)
        n_features = X.shape[1]
        n_samples = X.shape[0]

        # Calculate prior probabilities
        self.prior = {}
        for c in self.classes:
            self.prior[c] = np.sum(y == c) / n_samples

        # For each class and each feature, fit an EM (GMM) model
        self.gmm_params = {}  # {class: {feature_idx: (weights, mus, sigmas)}}
        for c in self.classes:
            self.gmm_params[c] = {}
            X_c = X[y == c]
            for j in range(n_features):
                em = EM(k=self.k, random_state=self.random_state)
                em.fit(X_c[:, j].reshape(-1, 1))
                weights, mus, sigmas = em.get_dist_params()
                self.gmm_params[c][j] = (weights.copy(), mus.copy(), sigmas.copy())

    def predict(self, X):
        """
        Return the predicted class labels for a given instance.
        Parameters
        ----------
        X : {array-like}, shape = [n_examples, n_features]
        """
        n_samples = X.shape[0]
        n_features = X.shape[1]

        # Compute log-posterior for each class (up to a constant)
        posteriors = np.zeros((n_samples, len(self.classes)))
        for idx, c in enumerate(self.classes):
            # Start with log-prior
            log_posterior = np.log(self.prior[c]) * np.ones(n_samples)
            # Multiply likelihoods across features (add in log space)
            for j in range(n_features):
                weights, mus, sigmas = self.gmm_params[c][j]
                likelihood = gmm_pdf(X[:, j], weights, mus, sigmas)
                log_posterior += np.log(likelihood + 1e-300)
            posteriors[:, idx] = log_posterior

        # Predict the class with the highest posterior
        preds = self.classes[np.argmax(posteriors, axis=1)]
        return preds

def model_evaluation(x_train, y_train, x_test, y_test, k, best_eta, best_eps, visualize_func=None):
    ''' 
    Read the full description of this function in the notebook.

    You should use visualization for self debugging using the provided
    visualization functions in the notebook.
    Make sure you return the accuracies according to the return dict.

    Parameters
    ----------
    x_train : array-like, shape = [n_train_examples, n_features]
      Training vectors, where n_examples is the number of examples and
      n_features is the number of features.
    y_train : array-like, shape = [n_train_examples]
      Target values.
    x_test : array-like, shape = [n_test_examples, n_features]
      Training vectors, where n_examples is the number of examples and
      n_features is the number of features.
    y_test : array-like, shape = [n_test_examples]
      Target values.
    k : Number of gaussians in each dimension
    best_eta : best eta from cv
    best_eps : best eta from cv
    ''' 

    lor_train_acc = None
    lor_test_acc = None
    bayes_train_acc = None
    bayes_test_acc = None

    # Train Logistic Regression
    lor = LogisticRegressionGD(eta=best_eta, eps=best_eps)
    lor.fit(x_train, y_train)
    lor_train_acc = np.mean(lor.predict(x_train) == y_train)
    lor_test_acc = np.mean(lor.predict(x_test) == y_test)

    # Train Naive Bayes
    nb = NaiveBayesGaussian(k=k)
    nb.fit(x_train, y_train)
    bayes_train_acc = np.mean(nb.predict(x_train) == y_train)
    bayes_test_acc = np.mean(nb.predict(x_test) == y_test)

    if visualize_func is not None:
        import matplotlib.pyplot as plt
        
        print(f"Logistic Regression - Train: {lor_train_acc:.4f}, Test: {lor_test_acc:.4f}")
        print(f"Naive Bayes         - Train: {bayes_train_acc:.4f}, Test: {bayes_test_acc:.4f}")
        
        visualize_func(x_train, y_train, lor, title="LR Decision Boundary")
        visualize_func(x_train, y_train, nb, title="NB Decision Boundary")
        
        plt.figure(figsize=(8, 5))
        plt.plot(range(len(lor.Js)), lor.Js)
        plt.title('LR Cost vs Iteration')
        plt.xlabel('Iteration')
        plt.ylabel('Cost')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.show()

    return {'lor_train_acc': lor_train_acc,
            'lor_test_acc': lor_test_acc,
            'bayes_train_acc': bayes_train_acc,
            'bayes_test_acc': bayes_test_acc}

def generate_datasets():
    from scipy.stats import multivariate_normal
    '''
    This function should have no input.
    It should generate the two dataset as described in the jupyter notebook,
    and return them according to the provided return dict.
    '''
    np.random.seed(42)
    n_samples = 500  # per class

    #########################################################################
    # Dataset A: Naive Bayes should outperform Logistic Regression
    # Strategy: Use features that are conditionally independent given the
    # class, but with non-linear (multi-modal) class-conditional densities.
    # NB handles this naturally; LR assumes a linear boundary and fails.
    #########################################################################
    # Class 0: two separated clusters (bimodal)
    a_c0_g1 = multivariate_normal.rvs(mean=[-3, -3, -3], cov=np.diag([0.5, 0.5, 0.5]), size=n_samples // 2)
    a_c0_g2 = multivariate_normal.rvs(mean=[3, 3, 3], cov=np.diag([0.5, 0.5, 0.5]), size=n_samples // 2)
    a_c0 = np.vstack([a_c0_g1, a_c0_g2])
    # Class 1: single cluster at the origin
    a_c1 = multivariate_normal.rvs(mean=[0, 0, 0], cov=np.diag([0.5, 0.5, 0.5]), size=n_samples)

    dataset_a_features = np.vstack([a_c0, a_c1])
    dataset_a_labels = np.array([0]*n_samples + [1]*n_samples)

    #########################################################################
    # Dataset B: Logistic Regression should outperform Naive Bayes
    # Strategy: Arrange clusters so both classes share the SAME x1 marginal
    # but differ in their JOINT (x1, x2) structure. The true boundary is
    # the diagonal line x2 = x1 - 2, which is linear and learnable by LR.
    # NB treats x1 and x2 independently and cannot capture this diagonal.
    #########################################################################
    sigma_b = 0.5
    cov_b = np.diag([sigma_b**2] * 3)
    # Class 0: clusters along the line x2 = x1
    offsets_0 = [(-3, -3), (-1, -1), (1, 1), (3, 3)]
    b_c0_parts = [multivariate_normal.rvs(mean=[ox, oy, 0], cov=cov_b, size=n_samples // 4)
                  for ox, oy in offsets_0]
    # Class 1: clusters along the line x2 = x1 - 4 (shifted down by 4)
    offsets_1 = [(-3, -3 - 4), (-1, -1 - 4), (1, 1 - 4), (3, 3 - 4)]
    b_c1_parts = [multivariate_normal.rvs(mean=[ox, oy, 0], cov=cov_b, size=n_samples // 4)
                  for ox, oy in offsets_1]

    dataset_b_features = np.vstack([np.vstack(b_c0_parts), np.vstack(b_c1_parts)])
    dataset_b_labels = np.array([0]*n_samples + [1]*n_samples)
    return{'dataset_a_features': dataset_a_features,
           'dataset_a_labels': dataset_a_labels,
           'dataset_b_features': dataset_b_features,
           'dataset_b_labels': dataset_b_labels
           }