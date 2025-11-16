"""
23andMe SNP data preprocessing module
Handles parsing, conversion, and preparation for WGAN training
"""

import pandas as pd
import numpy as np
from pathlib import Path
import pickle
from typing import Tuple, Dict, List, Optional
import warnings


class SNPPreprocessor:
    """Preprocessor for 23andMe format SNP data"""

    def __init__(self):
        self.snp_mapping = {}  # rsid -> (chromosome, position)
        self.genotype_encoder = {
            'AA': 0, 'TT': 0, 'CC': 0, 'GG': 0,  # Homozygous reference-like
            'AT': 1, 'TA': 1, 'AC': 1, 'CA': 1,  # Heterozygous
            'AG': 1, 'GA': 1, 'TC': 1, 'CT': 1,
            'TG': 1, 'GT': 1, 'CG': 1, 'GC': 1,
            '--': -1, 'DD': -1, 'II': -1, 'DI': -1, 'ID': -1  # Missing/Indel
        }
        self.common_snps = None
        self.reference_alleles = {}

    def parse_23andme_file(self, filepath: str) -> pd.DataFrame:
        """
        Parse a single 23andMe raw data file

        Args:
            filepath: Path to 23andMe txt file

        Returns:
            DataFrame with columns: rsid, chromosome, position, genotype
        """
        # Skip comment lines (start with #)
        data = []
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#') or line.strip() == '':
                    continue
                parts = line.strip().split('\t')
                if len(parts) >= 4:
                    rsid = parts[0]
                    chrom = parts[1]
                    pos = parts[2]
                    genotype = parts[3]
                    data.append([rsid, chrom, pos, genotype])

        df = pd.DataFrame(data, columns=['rsid', 'chromosome', 'position', 'genotype'])
        df['position'] = pd.to_numeric(df['position'], errors='coerce')
        return df

    def load_multiple_samples(self, file_paths: List[str],
                              labels: Optional[List] = None) -> Tuple[np.ndarray, np.ndarray, List]:
        """
        Load multiple 23andMe files and create a unified SNP matrix

        Args:
            file_paths: List of paths to 23andMe files
            labels: Optional condition labels for each sample

        Returns:
            Tuple of (SNP matrix, labels array, list of rsids)
        """
        if labels is None:
            labels = list(range(len(file_paths)))

        # First pass: identify common SNPs across all samples
        print("Identifying common SNPs across samples...")
        all_snps = []
        sample_data = []

        for i, fpath in enumerate(file_paths):
            print(f"  Loading sample {i+1}/{len(file_paths)}: {Path(fpath).name}")
            df = self.parse_23andme_file(fpath)
            sample_data.append(df)
            all_snps.append(set(df['rsid'].values))

        # Find intersection of all SNPs
        self.common_snps = list(set.intersection(*all_snps))
        self.common_snps.sort()  # Ensure consistent ordering
        print(f"Found {len(self.common_snps)} common SNPs across {len(file_paths)} samples")

        # Build SNP mapping from first sample
        first_df = sample_data[0]
        for _, row in first_df.iterrows():
            if row['rsid'] in self.common_snps:
                self.snp_mapping[row['rsid']] = (row['chromosome'], row['position'])

        # Second pass: create matrix
        print("Building SNP matrix...")
        n_samples = len(file_paths)
        n_snps = len(self.common_snps)
        snp_matrix = np.zeros((n_samples, n_snps), dtype=np.float32)

        # Create rsid to index mapping
        rsid_to_idx = {rsid: idx for idx, rsid in enumerate(self.common_snps)}

        for sample_idx, df in enumerate(sample_data):
            # Filter to common SNPs only
            df_filtered = df[df['rsid'].isin(self.common_snps)]

            for _, row in df_filtered.iterrows():
                snp_idx = rsid_to_idx[row['rsid']]
                genotype = row['genotype']

                # Encode genotype
                if genotype in self.genotype_encoder:
                    snp_matrix[sample_idx, snp_idx] = self.genotype_encoder[genotype]
                else:
                    # Handle unknown genotypes
                    if len(genotype) == 2:
                        # Count alternative alleles (simplified encoding)
                        snp_matrix[sample_idx, snp_idx] = 1  # Treat as heterozygous
                    else:
                        snp_matrix[sample_idx, snp_idx] = -1  # Missing

        # Store reference alleles for reconstruction
        self._infer_reference_alleles(sample_data)

        return snp_matrix, np.array(labels), self.common_snps

    def _infer_reference_alleles(self, sample_data: List[pd.DataFrame]):
        """Infer reference alleles from sample data for later reconstruction"""
        for rsid in self.common_snps:
            alleles = set()
            for df in sample_data:
                row = df[df['rsid'] == rsid]
                if not row.empty:
                    genotype = row.iloc[0]['genotype']
                    if len(genotype) == 2 and genotype != '--':
                        alleles.add(genotype[0])
                        alleles.add(genotype[1])
            self.reference_alleles[rsid] = sorted(list(alleles))

    def handle_missing_values(self, snp_matrix: np.ndarray,
                               strategy: str = 'mode') -> np.ndarray:
        """
        Handle missing values in SNP matrix

        Args:
            snp_matrix: SNP matrix with -1 for missing values
            strategy: 'mode' (most common), 'mean', or 'zero'

        Returns:
            Imputed SNP matrix
        """
        imputed = snp_matrix.copy()
        missing_mask = snp_matrix == -1

        if strategy == 'mode':
            # Replace with mode of each SNP
            for j in range(snp_matrix.shape[1]):
                col = snp_matrix[:, j]
                valid_values = col[col != -1]
                if len(valid_values) > 0:
                    mode_val = np.bincount(valid_values.astype(int)).argmax()
                    imputed[missing_mask[:, j], j] = mode_val
                else:
                    imputed[missing_mask[:, j], j] = 0
        elif strategy == 'mean':
            for j in range(snp_matrix.shape[1]):
                col = snp_matrix[:, j]
                valid_values = col[col != -1]
                if len(valid_values) > 0:
                    imputed[missing_mask[:, j], j] = np.mean(valid_values)
                else:
                    imputed[missing_mask[:, j], j] = 0
        elif strategy == 'zero':
            imputed[missing_mask] = 0
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        return imputed

    def save_mapping(self, filepath: str):
        """Save SNP mapping and metadata for later reconstruction"""
        metadata = {
            'snp_mapping': self.snp_mapping,
            'common_snps': self.common_snps,
            'reference_alleles': self.reference_alleles,
            'genotype_encoder': self.genotype_encoder
        }
        with open(filepath, 'wb') as f:
            pickle.dump(metadata, f)
        print(f"SNP mapping saved to {filepath}")

    def load_mapping(self, filepath: str):
        """Load SNP mapping and metadata"""
        with open(filepath, 'rb') as f:
            metadata = pickle.load(f)
        self.snp_mapping = metadata['snp_mapping']
        self.common_snps = metadata['common_snps']
        self.reference_alleles = metadata['reference_alleles']
        self.genotype_encoder = metadata['genotype_encoder']
        print(f"SNP mapping loaded from {filepath}")

    def numeric_to_genotype(self, numeric_matrix: np.ndarray) -> List[List[str]]:
        """
        Convert numeric SNP matrix back to genotype strings

        Args:
            numeric_matrix: Matrix of shape (n_samples, n_snps) with values 0, 1, 2

        Returns:
            List of genotype strings for each sample
        """
        genotypes = []

        for sample_idx in range(numeric_matrix.shape[0]):
            sample_genotypes = []
            for snp_idx, rsid in enumerate(self.common_snps):
                value = numeric_matrix[sample_idx, snp_idx]
                # Round to nearest integer
                value = int(np.round(np.clip(value, 0, 2)))

                # Convert to genotype string
                alleles = self.reference_alleles.get(rsid, ['A', 'G'])
                if len(alleles) >= 2:
                    ref, alt = alleles[0], alleles[1]
                else:
                    ref, alt = 'A', 'G'

                if value == 0:
                    genotype = ref + ref
                elif value == 1:
                    genotype = ref + alt
                else:  # value == 2
                    genotype = alt + alt

                sample_genotypes.append(genotype)
            genotypes.append(sample_genotypes)

        return genotypes


def create_label_encoder(labels: List) -> Tuple[Dict, Dict]:
    """
    Create label encoder for condition labels

    Returns:
        Tuple of (label_to_id, id_to_label) dictionaries
    """
    unique_labels = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(unique_labels)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return label_to_id, id_to_label


if __name__ == "__main__":
    # Example usage
    print("SNP Preprocessor initialized")
    preprocessor = SNPPreprocessor()

    # Test genotype encoding
    test_genotypes = ['AA', 'AG', 'GG', 'AT', 'CC', '--']
    for gt in test_genotypes:
        if gt in preprocessor.genotype_encoder:
            print(f"{gt} -> {preprocessor.genotype_encoder[gt]}")
