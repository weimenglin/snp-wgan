"""
Utility functions for SNP WGAN project
"""

import numpy as np
import torch
import random
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def set_seed(seed: int = None):
    """Set random seed for reproducibility"""
    if seed is None:
        seed = config.RANDOM_SEED

    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")


def get_device() -> torch.device:
    """Get the best available device"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_directories():
    """Create all necessary project directories"""
    directories = [
        config.DATA_RAW_DIR,
        config.DATA_PROCESSED_DIR,
        config.MODEL_SAVE_DIR,
        config.SYNTHETIC_OUTPUT_DIR,
        config.EVALUATION_OUTPUT_DIR
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Ensured directory exists: {directory}")


def calculate_snp_statistics(snp_matrix: np.ndarray) -> dict:
    """
    Calculate basic statistics for SNP matrix

    Args:
        snp_matrix: SNP genotype matrix (n_samples, n_snps)

    Returns:
        Dictionary of statistics
    """
    stats = {
        'n_samples': snp_matrix.shape[0],
        'n_snps': snp_matrix.shape[1],
        'genotype_distribution': {
            '0': float(np.mean(snp_matrix == 0)),
            '1': float(np.mean(snp_matrix == 1)),
            '2': float(np.mean(snp_matrix == 2))
        },
        'mean_minor_allele_freq': float(np.mean(snp_matrix) / 2),
        'missing_rate': float(np.mean(snp_matrix == -1)),
        'mean_heterozygosity': float(np.mean(snp_matrix == 1))
    }

    return stats


def compare_distributions(real_matrix: np.ndarray,
                          synthetic_matrix: np.ndarray) -> dict:
    """
    Quick comparison between real and synthetic SNP matrices

    Args:
        real_matrix: Real SNP data
        synthetic_matrix: Synthetic SNP data

    Returns:
        Comparison statistics
    """
    real_stats = calculate_snp_statistics(real_matrix)
    synth_stats = calculate_snp_statistics(synthetic_matrix)

    comparison = {
        'real': real_stats,
        'synthetic': synth_stats,
        'differences': {
            'mean_maf_diff': abs(real_stats['mean_minor_allele_freq'] -
                                  synth_stats['mean_minor_allele_freq']),
            'heterozygosity_diff': abs(real_stats['mean_heterozygosity'] -
                                        synth_stats['mean_heterozygosity'])
        }
    }

    return comparison


if __name__ == "__main__":
    print("Utility functions available:")
    print("  - set_seed(seed)")
    print("  - get_device()")
    print("  - count_parameters(model)")
    print("  - ensure_directories()")
    print("  - calculate_snp_statistics(snp_matrix)")
    print("  - compare_distributions(real, synthetic)")

    # Test
    ensure_directories()
    set_seed()
    device = get_device()
