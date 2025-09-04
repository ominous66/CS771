import numpy as np
import sklearn
from scipy.linalg import khatri_rao
from sklearn.svm import LinearSVC
from sklearn.linear_model import Lasso

# You are allowed to import any submodules of sklearn that learn linear models e.g. sklearn.svm etc
# You are not allowed to use other libraries such as keras, tensorflow etc
# You are not allowed to use any scipy routine other than khatri_rao

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_fit, my_map, my_decode etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here
# For example, functions to calculate next coordinate or step length

################################
# Non Editable Region Starting #
################################
def my_fit( X_train, y_train ):
################################
#  Non Editable Region Ending  #
################################

	 # Transform challenges to {-1, +1}
    X_tilde = 2 * X_train - 1
    # Map to 64-dimensional features
    feat = my_map(X_train)
    # Train LinearSVC
    model = LinearSVC(loss='hinge', C=1.0, tol=1e-4, max_iter=1000)
    model.fit(feat, y_train)
    # Extract weights and bias
    w = model.coef_.flatten()
    b = model.intercept_[0] if model.intercept_ is not None else 0
    return w, b


################################
# Non Editable Region Starting #
################################
def my_map( X ):
################################
#  Non Editable Region Ending  #
################################

 # Transform to {-1, +1}
    X_tilde = 2 * X - 1
    # Compute Kronecker product
    feat = khatri_rao(X_tilde.T, X_tilde.T).T
    return feat


################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################

	 # Construct matrix A (65 x 256)
    A = np.zeros((65, 256))
    for i in range(64):
        # alpha_i = (p_i - q_i + r_i - s_i) / 2
        A[i, 4*i] = 0.5    # p_i
        A[i, 4*i+1] = -0.5 # q_i
        A[i, 4*i+2] = 0.5  # r_i
        A[i, 4*i+3] = -0.5 # s_i
        if i > 0:
            # beta_{i-1} = (p_{i-1} - q_{i-1} - r_{i-1} + s_{i-1}) / 2
            A[i, 4*(i-1)] += 0.5
            A[i, 4*(i-1)+1] += -0.5
            A[i, 4*(i-1)+2] += -0.5
            A[i, 4*(i-1)+3] += 0.5
    # b = beta_63
    A[64, 4*63] = 0.5
    A[64, 4*63+1] = -0.5
    A[64, 4*63+2] = -0.5
    A[64, 4*63+3] = 0.5
    
    # Solve with Lasso (non-negative)
    model = Lasso(alpha=1e-6, positive=True, max_iter=10000)
    model.fit(A, w)
    x = model.coef_
    
    # Extract delays
    p = x[0::4]
    q = x[1::4]
    r = x[2::4]
    s = x[3::4]
    return p, q, r, s

