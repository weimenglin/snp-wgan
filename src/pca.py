"""
PCA dimensionality reduction module for SNP data
Handles transformation to/from latent space
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pickle
from typing import Tuple, Optional
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class SNPPCATransformer:
    """PCA transformer for SNP data with automatic component selection"""

    def __init__(self, variance_threshold: float = 0.90):
        """
        Args:
            variance_threshold: Cumulative variance to retain (0.0 to 1.0)
        """
        self.variance_threshold = variance_threshold
        self.scaler = StandardScaler()
        self.pca = None
        self.n_components = None
        self.explained_variance_ratio = None
        self.is_fitted = False

    def fit(self, snp_matrix: np.ndarray) -> 'SNPPCATransformer':
        """
        Fit PCA model to SNP data

        Args:
            snp_matrix: Shape (n_samples, n_snps)

        Returns:
            self
        """
        print(f"Fitting PCA on data with shape {snp_matrix.shape}")

        # Standardize the data
        snp_scaled = self.scaler.fit_transform(snp_matrix)

        # First, fit PCA with all components to determine how many to keep
        n_max_components = min(snp_matrix.shape[0], snp_matrix.shape[1])
        pca_full = PCA(n_components=n_max_components)
        pca_full.fit(snp_scaled)

        # Find number of components to retain desired variance
        cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
        self.n_components = np.argmax(cumulative_variance >= self.variance_threshold) + 1

        # Ensure at least 10 components for meaningful representation
        self.n_components = max(self.n_components, min(10, n_max_components))
        # Cap at a reasonable maximum
        self.n_components = min(self.n_components, 100, n_max_components)

        print(f"Selected {self.n_components} components "
              f"(explains {cumulative_variance[self.n_components-1]:.2%} of variance)")

        # Fit final PCA with selected components
        self.pca = PCA(n_components=self.n_components)
        self.pca.fit(snp_scaled)
        self.explained_variance_ratio = self.pca.explained_variance_ratio_

        self.is_fitted = True
        return self

    def transform(self, snp_matrix: np.ndarray) -> np.ndarray:
        """
        Transform SNP data to PCA space

        Args:
            snp_matrix: Shape (n_samples, n_snps)

        Returns:
            PCA-transformed data of shape (n_samples, n_components)
        """
        if not self.is_fitted:
            raise ValueError("PCA model not fitted. Call fit() first.")

        snp_scaled = self.scaler.transform(snp_matrix)
        return self.pca.transform(snp_scaled)

    def fit_transform(self, snp_matrix: np.ndarray) -> np.ndarray:
        """Fit and transform in one step"""
        self.fit(snp_matrix)
        return self.transform(snp_matrix)

    def inverse_transform(self, pca_data: np.ndarray) -> np.ndarray:
        """
        Transform PCA data back to SNP space

        Args:
            pca_data: Shape (n_samples, n_components)

        Returns:
            Reconstructed SNP data of shape (n_samples, n_snps)
        """
        if not self.is_fitted:
            raise ValueError("PCA model not fitted. Call fit() first.")

        snp_scaled = self.pca.inverse_transform(pca_data)
        snp_reconstructed = self.scaler.inverse_transform(snp_scaled)
        return snp_reconstructed

    def save(self, scaler_path: str = None, pca_path: str = None):
        """Save fitted models to disk"""
        if not self.is_fitted:
            raise ValueError("Models not fitted. Cannot save.")

        if scaler_path is None:
            scaler_path = config.SCALER_PATH
        if pca_path is None:
            pca_path = config.PCA_MODEL_PATH

        # Ensure directories exist
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        os.makedirs(os.path.dirname(pca_path), exist_ok=True)

        # Save scaler
        with open(scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)

        # Save PCA model and metadata
        pca_data = {
            'pca': self.pca,
            'n_components': self.n_components,
            'variance_threshold': self.variance_threshold,
            'explained_variance_ratio': self.explained_variance_ratio
        }
        with open(pca_path, 'wb') as f:
            pickle.dump(pca_data, f)

        print(f"Scaler saved to {scaler_path}")
        print(f"PCA model saved to {pca_path}")

    def load(self, scaler_path: str = None, pca_path: str = None):
        """Load fitted models from disk"""
        if scaler_path is None:
            scaler_path = config.SCALER_PATH
        if pca_path is None:
            pca_path = config.PCA_MODEL_PATH

        # Load scaler
        with open(scaler_path, 'rb') as f:
            self.scaler = pickle.load(f)

        # Load PCA model and metadata
        with open(pca_path, 'rb') as f:
            pca_data = pickle.load(f)

        self.pca = pca_data['pca']
        self.n_components = pca_data['n_components']
        self.variance_threshold = pca_data['variance_threshold']
        self.explained_variance_ratio = pca_data['explained_variance_ratio']
        self.is_fitted = True

        print(f"Models loaded successfully. {self.n_components} components.")

    def get_reconstruction_error(self, snp_matrix: np.ndarray) -> float:
        """Calculate mean squared reconstruction error"""
        if not self.is_fitted:
            raise ValueError("PCA model not fitted.")

        pca_data = self.transform(snp_matrix)
        reconstructed = self.inverse_transform(pca_data)
        mse = np.mean((snp_matrix - reconstructed) ** 2)
        return mse

    def visualize_variance(self):
        """Print variance explained by each component"""
        if not self.is_fitted:
            raise ValueError("PCA model not fitted.")

        print("\nVariance explained by principal components:")
        cumsum = 0
        for i, var in enumerate(self.explained_variance_ratio[:10]):
            cumsum += var
            print(f"  PC{i+1}: {var:.4f} (cumulative: {cumsum:.4f})")

        if self.n_components > 10:
            total_var = np.sum(self.explained_variance_ratio)
            print(f"  ...")
            print(f"  Total ({self.n_components} components): {total_var:.4f}")


def discretize_snp_values(snp_matrix: np.ndarray) -> np.ndarray:
    """
    Discretize continuous SNP values back to 0/1/2

    Args:
        snp_matrix: Continuous values from inverse PCA transform

    Returns:
        Discretized matrix with values 0, 1, or 2
    """
    # Round and clip to valid range
    discretized = np.round(snp_matrix).astype(int)
    discretized = np.clip(discretized, 0, 2)
    return discretized


if __name__ == "__main__":
    # Test with synthetic data
    print("Testing PCA Transformer...")

    # Create dummy SNP data
    np.random.seed(42)
    n_samples = 50
    n_snps = 1000

    # Simulate SNP data (0, 1, 2)
    dummy_snps = np.random.choice([0, 1, 2], size=(n_samples, n_snps),
                                   p=[0.5, 0.35, 0.15])

    # Test PCA transformer
    transformer = SNPPCATransformer(variance_threshold=0.90)
    pca_data = transformer.fit_transform(dummy_snps.astype(float))

    print(f"\nOriginal shape: {dummy_snps.shape}")
    print(f"PCA shape: {pca_data.shape}")

    # Test reconstruction
    reconstructed = transformer.inverse_transform(pca_data)
    discretized = discretize_snp_values(reconstructed)

    # Calculate accuracy
    accuracy = np.mean(discretized == dummy_snps)
    print(f"Reconstruction accuracy: {accuracy:.4f}")

    # Show variance
    transformer.visualize_variance()

    # Test save/load
    transformer.save()
    print("\nModel saved successfully")
