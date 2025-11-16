"""
Statistical validation tests for synthetic SNP data
Compares synthetic data against real data to evaluate quality
"""

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
from typing import Dict, Tuple, List
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class SyntheticDataValidator:
    """Comprehensive validation suite for synthetic SNP data"""

    def __init__(self, real_data: np.ndarray, synthetic_data: np.ndarray,
                 real_labels: np.ndarray = None, synthetic_labels: np.ndarray = None):
        """
        Args:
            real_data: Original SNP matrix (n_real, n_snps)
            synthetic_data: Synthetic SNP matrix (n_synthetic, n_snps)
            real_labels: Condition labels for real data
            synthetic_labels: Condition labels for synthetic data
        """
        self.real_data = real_data.astype(float)
        self.synthetic_data = synthetic_data.astype(float)
        self.real_labels = real_labels
        self.synthetic_labels = synthetic_labels
        self.results = {}

    def compute_allele_frequencies(self) -> Dict[str, float]:
        """
        Compare allele frequency distributions between real and synthetic data

        Returns:
            Dict with comparison metrics
        """
        print("Computing allele frequency comparison...")

        # Calculate allele frequencies (mean of each SNP column / 2)
        real_freq = np.mean(self.real_data, axis=0) / 2
        synthetic_freq = np.mean(self.synthetic_data, axis=0) / 2

        # Pearson correlation
        correlation, p_value = stats.pearsonr(real_freq, synthetic_freq)

        # Mean absolute error
        mae = np.mean(np.abs(real_freq - synthetic_freq))

        # Chi-square test for each SNP
        chi2_pvalues = []
        for j in range(self.real_data.shape[1]):
            # Count genotypes
            real_counts = np.bincount(self.real_data[:, j].astype(int), minlength=3)
            synth_counts = np.bincount(self.synthetic_data[:, j].astype(int), minlength=3)

            # Normalize to expected frequencies
            real_freq_dist = real_counts / real_counts.sum()
            synth_expected = real_freq_dist * synth_counts.sum()

            # Chi-square test
            if np.all(synth_expected > 0):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    chi2, pval = stats.chisquare(synth_counts, synth_expected)
                    chi2_pvalues.append(pval)

        # Proportion of SNPs with similar distribution (p > 0.05)
        similar_proportion = np.mean(np.array(chi2_pvalues) > 0.05)

        results = {
            'allele_freq_correlation': float(correlation),
            'allele_freq_correlation_pvalue': float(p_value),
            'allele_freq_mae': float(mae),
            'snp_distribution_similarity': float(similar_proportion)
        }

        self.results['allele_frequencies'] = results
        return results

    def compute_pca_overlap(self, n_components: int = 10) -> Dict[str, float]:
        """
        Evaluate overlap in PCA space between real and synthetic data

        Returns:
            Dict with PCA-based metrics
        """
        print("Computing PCA space overlap...")

        # Fit PCA on combined data
        combined = np.vstack([self.real_data, self.synthetic_data])
        pca = PCA(n_components=min(n_components, min(combined.shape)))
        combined_pca = pca.fit_transform(combined)

        # Split back
        real_pca = combined_pca[:len(self.real_data)]
        synthetic_pca = combined_pca[len(self.real_data):]

        # Compute centroid distances
        real_centroid = np.mean(real_pca, axis=0)
        synthetic_centroid = np.mean(synthetic_pca, axis=0)
        centroid_distance = np.linalg.norm(real_centroid - synthetic_centroid)

        # Compute variance overlap (compare covariance structures)
        real_var = np.var(real_pca, axis=0)
        synthetic_var = np.var(synthetic_pca, axis=0)
        variance_ratio = np.mean(np.minimum(real_var, synthetic_var) /
                                  np.maximum(real_var, synthetic_var))

        # Silhouette score (lower is better - means harder to distinguish)
        labels = np.array([0] * len(self.real_data) + [1] * len(self.synthetic_data))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            silhouette = silhouette_score(combined_pca, labels)

        results = {
            'pca_centroid_distance': float(centroid_distance),
            'pca_variance_overlap_ratio': float(variance_ratio),
            'pca_silhouette_score': float(silhouette),
            'explained_variance_ratio': float(np.sum(pca.explained_variance_ratio_))
        }

        self.results['pca_overlap'] = results
        return results

    def compute_hardy_weinberg_equilibrium(self) -> Dict[str, float]:
        """
        Test Hardy-Weinberg Equilibrium for synthetic data

        Returns:
            Dict with HWE test results
        """
        print("Testing Hardy-Weinberg Equilibrium...")

        def hwe_test(genotype_counts):
            """Chi-square test for HWE"""
            n = np.sum(genotype_counts)
            if n == 0:
                return 1.0

            # Observed counts
            n_AA, n_Aa, n_aa = genotype_counts

            # Allele frequencies
            p = (2 * n_AA + n_Aa) / (2 * n)
            q = 1 - p

            # Expected counts under HWE
            exp_AA = n * p * p
            exp_Aa = n * 2 * p * q
            exp_aa = n * q * q

            expected = np.array([exp_AA, exp_Aa, exp_aa])
            observed = np.array([n_AA, n_Aa, n_aa])

            # Chi-square test
            if np.all(expected > 0):
                chi2 = np.sum((observed - expected) ** 2 / expected)
                p_value = 1 - stats.chi2.cdf(chi2, df=1)
                return p_value
            return 1.0

        # Test real data
        real_hwe_pvalues = []
        for j in range(self.real_data.shape[1]):
            counts = np.bincount(self.real_data[:, j].astype(int), minlength=3)
            real_hwe_pvalues.append(hwe_test(counts))

        # Test synthetic data
        synthetic_hwe_pvalues = []
        for j in range(self.synthetic_data.shape[1]):
            counts = np.bincount(self.synthetic_data[:, j].astype(int), minlength=3)
            synthetic_hwe_pvalues.append(hwe_test(counts))

        # Proportion in HWE (p > 0.05)
        real_hwe_proportion = np.mean(np.array(real_hwe_pvalues) > 0.05)
        synthetic_hwe_proportion = np.mean(np.array(synthetic_hwe_pvalues) > 0.05)

        results = {
            'real_hwe_proportion': float(real_hwe_proportion),
            'synthetic_hwe_proportion': float(synthetic_hwe_proportion),
            'hwe_difference': float(abs(real_hwe_proportion - synthetic_hwe_proportion))
        }

        self.results['hardy_weinberg'] = results
        return results

    def compute_linkage_disequilibrium(self, num_pairs: int = 100) -> Dict[str, float]:
        """
        Compare linkage disequilibrium patterns

        Args:
            num_pairs: Number of SNP pairs to test

        Returns:
            Dict with LD comparison metrics
        """
        print(f"Computing linkage disequilibrium for {num_pairs} SNP pairs...")

        n_snps = self.real_data.shape[1]
        if n_snps < 2:
            return {'error': 'Not enough SNPs for LD calculation'}

        # Randomly sample SNP pairs
        np.random.seed(42)
        pairs = []
        for _ in range(num_pairs):
            i, j = np.random.choice(n_snps, 2, replace=False)
            pairs.append((i, j))

        # Calculate r² for each pair
        real_r2 = []
        synthetic_r2 = []

        for i, j in pairs:
            # Real data LD
            r_real, _ = stats.pearsonr(self.real_data[:, i], self.real_data[:, j])
            real_r2.append(r_real ** 2)

            # Synthetic data LD
            r_synth, _ = stats.pearsonr(self.synthetic_data[:, i], self.synthetic_data[:, j])
            synthetic_r2.append(r_synth ** 2)

        real_r2 = np.array(real_r2)
        synthetic_r2 = np.array(synthetic_r2)

        # Correlation of LD patterns
        ld_correlation, _ = stats.pearsonr(real_r2, synthetic_r2)

        # Mean absolute difference
        ld_mae = np.mean(np.abs(real_r2 - synthetic_r2))

        results = {
            'ld_pattern_correlation': float(ld_correlation),
            'ld_mae': float(ld_mae),
            'mean_real_r2': float(np.mean(real_r2)),
            'mean_synthetic_r2': float(np.mean(synthetic_r2))
        }

        self.results['linkage_disequilibrium'] = results
        return results

    def compute_nearest_neighbor_distance(self) -> Dict[str, float]:
        """
        Compute nearest neighbor distances to detect overfitting

        Returns:
            Dict with privacy/overfitting metrics
        """
        print("Computing nearest neighbor distances...")

        # Distance from synthetic to real (detect memorization)
        distances = cdist(self.synthetic_data, self.real_data, metric='euclidean')
        min_distances = np.min(distances, axis=1)

        # Also compute distances within real data (baseline)
        real_self_distances = cdist(self.real_data, self.real_data, metric='euclidean')
        np.fill_diagonal(real_self_distances, np.inf)
        min_real_distances = np.min(real_self_distances, axis=1)

        # Compare distributions
        # If synthetic data is too close to real, it's memorizing
        mean_synth_to_real = np.mean(min_distances)
        mean_real_to_real = np.mean(min_real_distances)

        # Ratio > 1 means synthetic is farther away (good for privacy)
        distance_ratio = mean_synth_to_real / mean_real_to_real

        results = {
            'mean_synthetic_to_real_distance': float(mean_synth_to_real),
            'mean_real_to_real_distance': float(mean_real_to_real),
            'distance_ratio': float(distance_ratio),
            'min_distance_to_real': float(np.min(min_distances)),
            'max_distance_to_real': float(np.max(min_distances))
        }

        self.results['nearest_neighbor'] = results
        return results

    def run_all_tests(self) -> Dict:
        """
        Run all validation tests

        Returns:
            Complete validation results
        """
        print("\n" + "=" * 60)
        print("Running Comprehensive Validation Suite")
        print("=" * 60)

        self.compute_allele_frequencies()
        self.compute_pca_overlap()
        self.compute_hardy_weinberg_equilibrium()
        self.compute_linkage_disequilibrium()
        self.compute_nearest_neighbor_distance()

        return self.results

    def generate_report(self, output_path: str = None) -> str:
        """
        Generate a comprehensive validation report

        Args:
            output_path: Path to save the report

        Returns:
            Report as string
        """
        if not self.results:
            self.run_all_tests()

        report = []
        report.append("=" * 60)
        report.append("SYNTHETIC SNP DATA VALIDATION REPORT")
        report.append("=" * 60)

        # Summary statistics
        report.append(f"\nData Summary:")
        report.append(f"  Real samples: {self.real_data.shape[0]}")
        report.append(f"  Synthetic samples: {self.synthetic_data.shape[0]}")
        report.append(f"  Number of SNPs: {self.real_data.shape[1]}")

        # Allele Frequencies
        if 'allele_frequencies' in self.results:
            af = self.results['allele_frequencies']
            report.append(f"\n1. ALLELE FREQUENCY COMPARISON")
            report.append(f"   Correlation: {af['allele_freq_correlation']:.4f}")
            report.append(f"   Mean Absolute Error: {af['allele_freq_mae']:.6f}")
            report.append(f"   Similar Distribution (%): {af['snp_distribution_similarity']*100:.1f}%")

            # Quality assessment
            if af['allele_freq_correlation'] > 0.95:
                report.append("   Status: EXCELLENT")
            elif af['allele_freq_correlation'] > 0.85:
                report.append("   Status: GOOD")
            else:
                report.append("   Status: NEEDS IMPROVEMENT")

        # PCA Overlap
        if 'pca_overlap' in self.results:
            pca = self.results['pca_overlap']
            report.append(f"\n2. PCA SPACE OVERLAP")
            report.append(f"   Centroid Distance: {pca['pca_centroid_distance']:.4f}")
            report.append(f"   Variance Overlap Ratio: {pca['pca_variance_overlap_ratio']:.4f}")
            report.append(f"   Silhouette Score: {pca['pca_silhouette_score']:.4f}")

            # Lower silhouette is better (harder to distinguish)
            if pca['pca_silhouette_score'] < 0.3:
                report.append("   Status: EXCELLENT (Hard to distinguish)")
            elif pca['pca_silhouette_score'] < 0.5:
                report.append("   Status: GOOD")
            else:
                report.append("   Status: DISTINGUISHABLE")

        # Hardy-Weinberg Equilibrium
        if 'hardy_weinberg' in self.results:
            hwe = self.results['hardy_weinberg']
            report.append(f"\n3. HARDY-WEINBERG EQUILIBRIUM")
            report.append(f"   Real Data HWE (%): {hwe['real_hwe_proportion']*100:.1f}%")
            report.append(f"   Synthetic Data HWE (%): {hwe['synthetic_hwe_proportion']*100:.1f}%")
            report.append(f"   Difference: {hwe['hwe_difference']*100:.1f}%")

        # Linkage Disequilibrium
        if 'linkage_disequilibrium' in self.results:
            ld = self.results['linkage_disequilibrium']
            report.append(f"\n4. LINKAGE DISEQUILIBRIUM PATTERN")
            report.append(f"   LD Correlation: {ld['ld_pattern_correlation']:.4f}")
            report.append(f"   LD MAE: {ld['ld_mae']:.6f}")

            if ld['ld_pattern_correlation'] > 0.8:
                report.append("   Status: LD PATTERNS PRESERVED")
            else:
                report.append("   Status: LD PATTERNS PARTIALLY PRESERVED")

        # Privacy/Overfitting
        if 'nearest_neighbor' in self.results:
            nn = self.results['nearest_neighbor']
            report.append(f"\n5. PRIVACY/OVERFITTING CHECK")
            report.append(f"   Distance Ratio: {nn['distance_ratio']:.4f}")
            report.append(f"   Mean Distance to Real: {nn['mean_synthetic_to_real_distance']:.4f}")

            if nn['distance_ratio'] > 1.0:
                report.append("   Status: LOW MEMORIZATION RISK")
            else:
                report.append("   Status: POTENTIAL MEMORIZATION")

        report.append("\n" + "=" * 60)
        report.append("END OF REPORT")
        report.append("=" * 60)

        report_text = "\n".join(report)

        # Save report
        if output_path is None:
            output_path = os.path.join(config.EVALUATION_OUTPUT_DIR, "validation_report.txt")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report_text)

        # Also save raw results as JSON
        json_path = output_path.replace('.txt', '.json')
        with open(json_path, 'w') as f:
            json.dump(self.results, f, indent=2)

        print(f"\nReport saved to: {output_path}")
        print(f"Raw results saved to: {json_path}")

        return report_text


if __name__ == "__main__":
    print("Validation module ready.")
    print("Use: SyntheticDataValidator(real_snps, synthetic_snps).run_all_tests()")
