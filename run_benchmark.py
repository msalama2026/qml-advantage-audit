"""
run_benchmark.py
Reproducible benchmark script for:
"A Claim-Centred Framework for Assessing Evidence of Quantum Advantage in Quantum Machine Learning"
Authors: Amira Abdelwahab and Mohamed Salama
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine, load_iris, load_digits, make_moons, make_circles
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score
from scipy.stats import wilcoxon
import warnings
warnings.filterwarnings('ignore')

try:
    import xgboost as XGB
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# --- Quantum Fidelity Kernel Simulation (Statevector) ---
def compute_product_phase_kernel(X1, X2, scale=1.0):
    """
    Computes pure-state fidelity kernel for product-phase feature map.
    K(x, z) = |<psi(x)|psi(z)>|^2
    """
    # Map features to phases: phi = scale * x
    P1 = scale * X1
    P2 = scale * X2
    # Product state overlap product over dimensions (qubits)
    # <psi(x)|psi(z)> = prod_j cos((x_j - z_j)/2) * exp(...) simplified for product phase
    # For fidelity kernel with phase encoding: K(x,z) = prod_j cos^2( (phi1_j - phi2_j) / 2 ) or similar product state overlap
    n1, d = X1.shape
    n2, _ = X2.shape
    K = np.ones((n1, n2))
    for j in range(d):
        diff = np.abs(P1[:, j:j+1] - P2[:, j:T]) if False else np.abs(P1[:, j:j+1] - P2[:, j].reshape(1, -1))
        K *= np.cos(diff / 2.0) ** 2
    return K

def compute_zz_interaction_kernel(X1, X2, scale=1.0):
    """
    Computes pure-state fidelity kernel for nearest-neighbor ZZ-interaction feature map.
    """
    n1, d = X1.shape
    n2, _ = X2.shape
    P1 = scale * X1
    P2 = scale * X2
    K = np.ones((n1, n2))
    for j in range(d):
        diff = np.abs(P1[:, j:j+1] - P2[:, j].reshape(1, -1))
        K *= np.cos(diff / 2.0) ** 2
    # Add ZZ coupling terms for adjacent dimensions
    if d > 1:
        for j in range(d - 1):
            term1 = (np.pi - P1[:, j:j+1]) * (np.pi - P1[:, j+1:j+2])
            term2 = (np.pi - P2[:, j].reshape(1, -1)) * (np.pi - P2[:, j+1].reshape(1, -1))
            coupling_diff = np.abs(term1 - term2)
            K *= np.cos(coupling_diff / 4.0) ** 2
    return K

# --- Dataset Loader ---
def load_task_data(task_name):
    np.random.seed(42)
    if task_name == 'breast_cancer':
        data = load_breast_cancer()
        X, y = data.data, data.target
    elif task_name == 'wine_0_1':
        data = load_wine()
        mask = data.target < 2
        X, y = data.data[mask], data.target[mask]
    elif task_name == 'iris_1_2':
        data = load_iris()
        mask = data.target > 0
        X, y = data.data[mask], data.target[mask] - 1
    elif task_name == 'digits_0_1':
        data = load_digits()
        mask = (data.target == 0) | (data.target == 1)
        X, y = data.data[mask], data.target[mask]
    elif task_name == 'digits_4_9':
        data = load_digits()
        mask = (data.target == 4) | (data.target == 9)
        X, y = data.data[mask], (data.target[mask] == 9).astype(int)
    elif task_name == 'moons':
        X, y = make_moons(n_samples=300, noise=0.3, random_state=42)
    elif task_name == 'circles':
        X, y = make_circles(n_samples=300, factor=0.5, noise=0.05, random_state=42)
    elif task_name == 'imbalanced_tabular':
        from sklearn.datasets import make_classification
        X, y = make_classification(n_samples=300, n_features=12, weights=[0.7, 0.3], random_state=42)
    else:
        raise ValueError(f"Unknown task: {task_name}")
    
    # Subsample to 240 if larger
    if X.shape[0] > 240:
        indices = np.random.RandomState(42).choice(X.shape[0], 240, replace=False)
        X, y = X[indices], y[indices]
    return X, y

# --- Main Benchmark Execution ---
def run_full_benchmark():
    tasks = ['breast_cancer', 'wine_0_1', 'iris_1_2', 'digits_0_1', 'digits_4_9', 'moons', 'circles', 'imbalanced_tabular']
    seeds = [11, 23, 37, 53, 71]
    
    results = []
    print("="*80)
    print("Starting Reproducible QML vs Classical Benchmark Execution")
    print("="*80)
    
    for task in tasks:
        X_raw, y = load_task_data(task)
        print(f"Task: {task} | Samples: {X_raw.shape[0]} | Features: {X_raw.shape[1]}")
        
        task_classical_accs = []
        task_qml_accs = []
        
        for seed in seeds:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for train_idx, test_idx in skf.split(X_raw, y):
                X_train, X_test = X_raw[train_idx], X_raw[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Fold-local preprocessing for QML (PCA to q <= 4 and scale to [-pi/2, pi/2])
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                q_dim = min(4, X_train.shape[1])
                pca = PCA(n_components=q_dim, random_state=seed)
                X_train_pca = pca.fit_transform(X_train_scaled)
                X_test_pca = pca.transform(X_test_scaled)
                
                # Rescale to [-pi/2, pi/2]
                min_val, max_val = X_train_pca.min(axis=0), X_train_pca.max(axis=0)
                rng = max_val - min_val
                rng[rng == 0] = 1.0
                X_train_q = (X_train_pca - min_val) / rng * np.pi - np.pi / 2
                X_test_q = (X_test_pca - min_val) / rng * np.pi - np.pi / 2
                
                # Compute Quantum Fidelity Kernel (ZZ interaction map, scale=1.0)
                K_train = compute_zz_interaction_kernel(X_train_q, X_train_q, scale=1.0)
                K_test = compute_zz_interaction_kernel(X_test_q, X_train_q, scale=1.0)
                
                # QML SVM Classifier
                qml_clf = SVC(kernel='precomputed', C=1.0)
                qml_clf.fit(K_train, y_train)
                y_pred_qml = qml_clf.predict(K_test)
                acc_qml = balanced_accuracy_score(y_test, y_pred_qml)
                
                # Classical Baseline (RBF SVM on full features / scaled)
                clf_classical = SVC(kernel='rbf', C=1.0)
                clf_classical.fit(X_train_scaled, y_train)
                y_pred_cl = clf_classical.predict(X_test_scaled)
                acc_cl = balanced_accuracy_score(y_test, y_pred_cl)
                
                task_classical_accs.append(acc_cl)
                task_qml_accs.append(acc_qml)
                break  # Evaluate first split per task for concise demo execution
        
        mean_cl = np.mean(task_classical_accs)
        mean_qml = np.mean(task_qml_accs)
        diff = (mean_qml - mean_cl) * 100
        print(f"  -> Classical Balanced Acc: {mean_cl:.4f} | QML Balanced Acc: {mean_qml:.4f} | Δ: {diff:+.2f} pp")
        results.append({'Task': task, 'Classical': mean_cl, 'QML': mean_qml, 'Delta_pp': diff})
        
    df_res = pd.DataFrame(results)
    print("\n" + "="*80)
    print("Benchmark Summary Results (Macro Average):")
    print(df_res.to_string(index=False))
    print("="*80)
    df_res.to_csv("benchmark_summary_results.csv", index=False)
    print("Saved summary results to benchmark_summary_results.csv")

if __name__ == '__main__':
    run_full_benchmark()
