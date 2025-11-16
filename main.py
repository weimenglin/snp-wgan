#!/usr/bin/env python3
"""
Main entry point for SNP WGAN synthesis pipeline
"""

import argparse
import sys
import os
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from src.utils import set_seed, ensure_directories, get_device
from src.preprocessing import SNPPreprocessor, create_label_encoder
from src.pca import SNPPCATransformer
from src.models import ConditionalWGAN
from src.train import WGANTrainer
from src.synthesize import SNPSynthesizer
from evaluation.statistical_tests import SyntheticDataValidator
from evaluation.privacy_tests import PrivacyRiskAssessor
from evaluation.gedmatch_export import GEDmatchValidator


def train_pipeline(data_files: list, labels: list, num_epochs: int = 1000):
    """
    Complete training pipeline

    Args:
        data_files: List of 23andMe file paths
        labels: Condition labels for each file
        num_epochs: Number of training epochs
    """
    print("=" * 70)
    print("SNP WGAN Training Pipeline")
    print("=" * 70)

    # Setup
    set_seed()
    ensure_directories()

    # Step 1: Preprocess data
    print("\n[1/5] Preprocessing SNP data...")
    preprocessor = SNPPreprocessor()
    snp_matrix, label_array, snp_list = preprocessor.load_multiple_samples(
        data_files, labels
    )
    snp_matrix = preprocessor.handle_missing_values(snp_matrix, strategy='mode')
    preprocessor.save_mapping(config.SNP_MAPPING_FILE)

    print(f"  SNP matrix shape: {snp_matrix.shape}")

    # Encode labels
    label_to_id, id_to_label = create_label_encoder(labels)
    encoded_labels = np.array([label_to_id[l] for l in labels])
    num_conditions = len(label_to_id)
    print(f"  Number of conditions: {num_conditions}")
    print(f"  Label mapping: {label_to_id}")

    # Step 2: PCA transformation
    print("\n[2/5] Applying PCA transformation...")
    pca_transformer = SNPPCATransformer(
        variance_threshold=config.PCA_VARIANCE_THRESHOLD
    )
    pca_data = pca_transformer.fit_transform(snp_matrix.astype(float))
    pca_transformer.save()
    print(f"  PCA data shape: {pca_data.shape}")
    print(f"  Compression ratio: {snp_matrix.shape[1] / pca_data.shape[1]:.1f}x")

    # Step 3: Initialize WGAN
    print("\n[3/5] Initializing cWGAN-GP model...")
    model = ConditionalWGAN(
        pca_dim=pca_data.shape[1],
        num_conditions=num_conditions
    )

    # Step 4: Train
    print("\n[4/5] Training WGAN...")
    model_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')
    trainer = WGANTrainer(model, pca_data, encoded_labels)
    history = trainer.train(num_epochs=num_epochs, save_path=model_path)

    # Step 5: Save metadata
    print("\n[5/5] Saving metadata...")
    import pickle
    metadata = {
        'label_to_id': label_to_id,
        'id_to_label': id_to_label,
        'num_conditions': num_conditions,
        'pca_dim': pca_data.shape[1],
        'n_snps': snp_matrix.shape[1],
        'training_history': history
    }
    metadata_path = os.path.join(config.MODEL_SAVE_DIR, 'training_metadata.pkl')
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)

    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"  Model saved to: {model_path}")
    print(f"  Metadata saved to: {metadata_path}")

    return model, pca_transformer, preprocessor, metadata


def synthesize_data(num_samples: int = 100, conditions: list = None):
    """
    Generate synthetic SNP data

    Args:
        num_samples: Number of samples to generate
        conditions: List of condition IDs (if None, uses condition 0)
    """
    print("=" * 70)
    print("Synthetic SNP Data Generation")
    print("=" * 70)

    set_seed()

    # Load synthesizer
    print("\nLoading models...")
    synthesizer = SNPSynthesizer()

    # Set conditions
    if conditions is None:
        conditions = np.zeros(num_samples, dtype=int)
    else:
        conditions = np.array(conditions * (num_samples // len(conditions) + 1))[:num_samples]

    # Generate
    print(f"\nGenerating {num_samples} synthetic samples...")
    synthetic_snps = synthesizer.generate_synthetic_snps(conditions)

    print(f"  Generated matrix shape: {synthetic_snps.shape}")

    # Export to 23andMe format
    print("\nExporting to 23andMe format...")
    output_files = synthesizer.to_23andme_format(synthetic_snps)

    print(f"\nGenerated {len(output_files)} files in {config.SYNTHETIC_OUTPUT_DIR}")

    # Validate for GEDmatch
    print("\nValidating GEDmatch compatibility...")
    validator = GEDmatchValidator()
    for fpath in output_files[:3]:  # Check first 3
        result = validator.validate_23andme_file(fpath)
        if result['valid']:
            print(f"  {Path(fpath).name}: VALID")
        else:
            print(f"  {Path(fpath).name}: NEEDS FIXING")

    print("\n" + "=" * 70)
    print("Synthesis Complete!")
    print("=" * 70)

    return synthetic_snps, output_files


def evaluate_synthetic(real_matrix: np.ndarray, synthetic_matrix: np.ndarray,
                       real_labels: np.ndarray = None):
    """
    Comprehensive evaluation of synthetic data

    Args:
        real_matrix: Original SNP data
        synthetic_matrix: Synthetic SNP data
        real_labels: Labels for real data (for attribute inference test)
    """
    print("=" * 70)
    print("Synthetic Data Evaluation")
    print("=" * 70)

    # Statistical validation
    print("\n[1/2] Running statistical validation...")
    stat_validator = SyntheticDataValidator(real_matrix, synthetic_matrix)
    stat_results = stat_validator.run_all_tests()
    stat_report = stat_validator.generate_report()
    print(stat_report)

    # Privacy assessment
    print("\n[2/2] Running privacy risk assessment...")
    privacy_assessor = PrivacyRiskAssessor(real_matrix, synthetic_matrix, real_labels)
    privacy_results = privacy_assessor.run_all_privacy_tests()
    privacy_report = privacy_assessor.generate_privacy_report()
    print(privacy_report)

    print("\n" + "=" * 70)
    print("Evaluation Complete!")
    print("=" * 70)

    return {
        'statistical': stat_results,
        'privacy': privacy_results
    }


def create_demo_data():
    """Create demo data for testing"""
    print("Creating demo data for testing...")

    n_samples = 50
    n_snps = 1000

    # Create two populations
    snp_matrix = np.zeros((n_samples, n_snps), dtype=np.float32)
    labels = []

    for i in range(n_samples):
        if i < n_samples // 2:
            probs = [0.4, 0.4, 0.2]
            labels.append('PopA')
        else:
            probs = [0.6, 0.3, 0.1]
            labels.append('PopB')

        snp_matrix[i] = np.random.choice([0, 1, 2], size=n_snps, p=probs)

    # Create mock 23andMe files
    ensure_directories()

    for i in range(n_samples):
        filepath = os.path.join(config.DATA_RAW_DIR, f'sample_{i+1}.txt')
        with open(filepath, 'w') as f:
            f.write("# rsid\tchromosome\tposition\tgenotype\n")
            for j in range(n_snps):
                rsid = f'rs{1000000 + j}'
                chrom = str((j % 22) + 1)
                pos = 1000000 + j * 100
                val = int(snp_matrix[i, j])
                if val == 0:
                    genotype = 'AA'
                elif val == 1:
                    genotype = 'AG'
                else:
                    genotype = 'GG'
                f.write(f"{rsid}\t{chrom}\t{pos}\t{genotype}\n")

    print(f"Created {n_samples} demo files in {config.DATA_RAW_DIR}")

    # Save labels
    import pickle
    labels_path = os.path.join(config.DATA_RAW_DIR, 'labels.pkl')
    with open(labels_path, 'wb') as f:
        pickle.dump(labels, f)

    print(f"Labels saved to {labels_path}")
    return snp_matrix, labels


def main():
    parser = argparse.ArgumentParser(description='SNP WGAN Synthesis Pipeline')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Create demo data for testing')

    # Train command
    train_parser = subparsers.add_parser('train', help='Train WGAN model')
    train_parser.add_argument('--epochs', type=int, default=1000,
                              help='Number of training epochs')

    # Synthesize command
    synth_parser = subparsers.add_parser('synthesize', help='Generate synthetic data')
    synth_parser.add_argument('--num-samples', type=int, default=100,
                              help='Number of synthetic samples')
    synth_parser.add_argument('--conditions', type=int, nargs='+', default=None,
                              help='Condition IDs to generate')

    # Evaluate command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate synthetic data')

    args = parser.parse_args()

    if args.command == 'demo':
        create_demo_data()

    elif args.command == 'train':
        # Load data files and labels
        data_files = sorted([
            os.path.join(config.DATA_RAW_DIR, f)
            for f in os.listdir(config.DATA_RAW_DIR)
            if f.endswith('.txt')
        ])

        if len(data_files) == 0:
            print("No data files found. Run 'python main.py demo' first.")
            sys.exit(1)

        # Load labels
        import pickle
        labels_path = os.path.join(config.DATA_RAW_DIR, 'labels.pkl')
        if os.path.exists(labels_path):
            with open(labels_path, 'rb') as f:
                labels = pickle.load(f)
        else:
            # Default labels
            labels = [f'Sample_{i}' for i in range(len(data_files))]

        train_pipeline(data_files, labels, num_epochs=args.epochs)

    elif args.command == 'synthesize':
        synthesize_data(num_samples=args.num_samples, conditions=args.conditions)

    elif args.command == 'evaluate':
        print("Run evaluation from Jupyter notebook or provide data paths")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
