"""
Synthetic SNP data generation module
Generates synthetic data and exports to various formats
"""

import numpy as np
import torch
import os
import sys
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.models import ConditionalWGAN
from src.pca import SNPPCATransformer, discretize_snp_values
from src.preprocessing import SNPPreprocessor


class SNPSynthesizer:
    """Synthesizer for generating fake SNP data using trained WGAN"""

    def __init__(self, model_path: str = None, pca_path: str = None,
                 scaler_path: str = None, mapping_path: str = None):
        """
        Load all necessary components for synthesis

        Args:
            model_path: Path to trained WGAN model
            pca_path: Path to PCA model
            scaler_path: Path to scaler
            mapping_path: Path to SNP mapping
        """
        self.model_path = model_path or os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
        self.pca_path = pca_path or config.PCA_MODEL_PATH
        self.scaler_path = scaler_path or config.SCALER_PATH
        self.mapping_path = mapping_path or config.SNP_MAPPING_FILE

        # Load components
        self._load_components()

    def _load_components(self):
        """Load all required models and metadata"""
        print("Loading synthesis components...")

        # Load model configuration
        checkpoint = torch.load(self.model_path, map_location='cpu')
        model_config = checkpoint['config']

        # Initialize and load WGAN
        self.wgan = ConditionalWGAN(
            pca_dim=model_config['pca_dim'],
            num_conditions=model_config['num_conditions'],
            latent_dim=model_config['latent_dim'],
            condition_dim=model_config['condition_dim'],
            hidden_dim=model_config['hidden_dim'],
            num_layers=model_config['num_layers']
        )
        self.wgan.load(self.model_path)

        # Load PCA transformer
        self.pca_transformer = SNPPCATransformer()
        self.pca_transformer.load(self.scaler_path, self.pca_path)

        # Load SNP preprocessor with mapping
        self.preprocessor = SNPPreprocessor()
        self.preprocessor.load_mapping(self.mapping_path)

        print("All components loaded successfully!")

    def generate_synthetic_snps(self, conditions: np.ndarray,
                                  num_samples: int = None) -> np.ndarray:
        """
        Generate synthetic SNP data

        Args:
            conditions: Array of condition labels (as integers)
            num_samples: Total number of samples to generate

        Returns:
            Synthetic SNP matrix (n_samples, n_snps)
        """
        # Generate PCA representations
        print(f"Generating {num_samples or len(conditions)} synthetic samples...")
        fake_pca = self.wgan.generate(conditions, num_samples=num_samples)

        # Inverse PCA transform
        print("Applying inverse PCA transformation...")
        fake_snps_continuous = self.pca_transformer.inverse_transform(fake_pca)

        # Discretize to valid SNP values (0, 1, 2)
        print("Discretizing to valid SNP genotypes...")
        fake_snps = discretize_snp_values(fake_snps_continuous)

        return fake_snps

    def to_23andme_format(self, snp_matrix: np.ndarray,
                           output_dir: str = None,
                           sample_prefix: str = "synthetic") -> List[str]:
        """
        Convert synthetic SNP matrix to 23andMe file format

        Args:
            snp_matrix: Synthetic SNP matrix (n_samples, n_snps)
            output_dir: Directory to save output files
            sample_prefix: Prefix for output filenames

        Returns:
            List of paths to generated files
        """
        if output_dir is None:
            output_dir = config.SYNTHETIC_OUTPUT_DIR

        os.makedirs(output_dir, exist_ok=True)

        # Convert numeric to genotype strings
        print("Converting to genotype strings...")
        genotypes = self.preprocessor.numeric_to_genotype(snp_matrix)

        output_files = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for sample_idx in range(snp_matrix.shape[0]):
            filename = f"{sample_prefix}_{sample_idx+1}_{timestamp}.txt"
            filepath = os.path.join(output_dir, filename)

            with open(filepath, 'w') as f:
                # Write 23andMe header
                f.write("# rsid\tchromosome\tposition\tgenotype\n")
                f.write(f"# Generated synthetic data - {timestamp}\n")
                f.write("#\n")

                # Write SNP data
                for snp_idx, rsid in enumerate(self.preprocessor.common_snps):
                    chrom, pos = self.preprocessor.snp_mapping[rsid]
                    genotype = genotypes[sample_idx][snp_idx]
                    f.write(f"{rsid}\t{chrom}\t{pos}\t{genotype}\n")

            output_files.append(filepath)
            print(f"  Generated: {filename}")

        return output_files

    def to_matrix_format(self, snp_matrix: np.ndarray,
                          output_path: str = None) -> str:
        """
        Save synthetic SNP data as numpy matrix with metadata

        Args:
            snp_matrix: Synthetic SNP matrix
            output_path: Output file path

        Returns:
            Path to saved file
        """
        if output_path is None:
            output_path = os.path.join(config.SYNTHETIC_OUTPUT_DIR,
                                        "synthetic_matrix.npz")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Save matrix and metadata
        np.savez(
            output_path,
            snp_matrix=snp_matrix,
            snp_ids=np.array(self.preprocessor.common_snps),
            timestamp=datetime.now().isoformat()
        )

        print(f"Matrix saved to {output_path}")
        return output_path

    def batch_generate(self, num_samples_per_condition: Dict[int, int],
                        output_format: str = '23andme',
                        output_dir: str = None) -> dict:
        """
        Generate multiple synthetic samples for different conditions

        Args:
            num_samples_per_condition: Dict mapping condition_id -> num_samples
            output_format: '23andme' or 'matrix'
            output_dir: Output directory

        Returns:
            Dict with generation results
        """
        all_conditions = []
        all_matrices = []
        results = {'files': [], 'total_samples': 0}

        for condition_id, num_samples in num_samples_per_condition.items():
            print(f"\nGenerating {num_samples} samples for condition {condition_id}...")

            conditions = np.array([condition_id] * num_samples)
            snp_matrix = self.generate_synthetic_snps(conditions)

            all_conditions.extend([condition_id] * num_samples)
            all_matrices.append(snp_matrix)

        # Combine all matrices
        combined_matrix = np.vstack(all_matrices)
        results['total_samples'] = combined_matrix.shape[0]

        # Export based on format
        if output_format == '23andme':
            files = self.to_23andme_format(combined_matrix, output_dir)
            results['files'] = files
        elif output_format == 'matrix':
            matrix_path = self.to_matrix_format(combined_matrix)
            results['matrix_path'] = matrix_path

        results['conditions'] = all_conditions
        return results


def synthesize_from_trained_model(num_samples: int = 10,
                                   conditions: List[int] = None,
                                   output_format: str = '23andme'):
    """
    Quick function to generate synthetic data from a trained model

    Args:
        num_samples: Number of samples to generate
        conditions: List of condition labels (if None, uses all available)
        output_format: '23andme' or 'matrix'
    """
    print("=" * 60)
    print("SNP Data Synthesis")
    print("=" * 60)

    synthesizer = SNPSynthesizer()

    if conditions is None:
        # Default to condition 0
        conditions = np.zeros(num_samples, dtype=int)
    else:
        # Ensure enough conditions for num_samples
        conditions = np.array(conditions * (num_samples // len(conditions) + 1))[:num_samples]

    # Generate synthetic SNPs
    synthetic_snps = synthesizer.generate_synthetic_snps(conditions)

    print(f"\nGenerated {synthetic_snps.shape[0]} synthetic samples")
    print(f"Each sample has {synthetic_snps.shape[1]} SNPs")

    # Export
    if output_format == '23andme':
        files = synthesizer.to_23andme_format(synthetic_snps)
        print(f"\nGenerated {len(files)} 23andMe format files")
    else:
        path = synthesizer.to_matrix_format(synthetic_snps)
        print(f"\nSaved matrix to {path}")

    return synthetic_snps


if __name__ == "__main__":
    print("SNP Synthesizer ready.")
    print("Use: synthesize_from_trained_model(num_samples, conditions, output_format)")
