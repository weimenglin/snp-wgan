"""
Privacy risk assessment for synthetic SNP data
Tests for membership inference and attribute inference attacks
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy.spatial.distance import cdist
import warnings
from typing import Dict, Tuple
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class PrivacyRiskAssessor:
    """Assess privacy risks of synthetic SNP data"""

    def __init__(self, real_data: np.ndarray, synthetic_data: np.ndarray,
                 real_attributes: np.ndarray = None):
        """
        Args:
            real_data: Original SNP matrix (n_real, n_snps)
            synthetic_data: Synthetic SNP matrix (n_synthetic, n_snps)
            real_attributes: Sensitive attributes for real samples (e.g., disease status)
        """
        self.real_data = real_data.astype(float)
        self.synthetic_data = synthetic_data.astype(float)
        self.real_attributes = real_attributes
        self.results = {}

    def membership_inference_attack(self, n_shadow_models: int = 5) -> Dict[str, float]:
        """
        Simulate membership inference attack

        An attacker tries to determine if a specific sample was used to train the model.
        Lower accuracy (closer to 50%) means better privacy.

        Args:
            n_shadow_models: Number of shadow models to train

        Returns:
            Dict with attack results
        """
        print("Running membership inference attack simulation...")

        # Create "in" and "out" samples for training attack model
        # In samples: real training data
        # Out samples: random data that wasn't used for training

        n_real = len(self.real_data)
        n_synthetic = len(self.synthetic_data)

        # Generate random "out" samples (not in training)
        # Use synthetic data's statistics to generate similar but different data
        mean = np.mean(self.synthetic_data, axis=0)
        std = np.std(self.synthetic_data, axis=0) + 1e-6

        out_samples = np.random.randn(n_real, self.real_data.shape[1]) * std + mean
        out_samples = np.round(np.clip(out_samples, 0, 2))

        # Create attack dataset
        # Features: distance to nearest synthetic sample
        attack_features_in = []
        attack_features_out = []

        for sample in self.real_data:
            # Distance to nearest synthetic sample
            distances = cdist(sample.reshape(1, -1), self.synthetic_data, metric='euclidean')
            min_dist = np.min(distances)
            mean_dist = np.mean(distances)
            attack_features_in.append([min_dist, mean_dist])

        for sample in out_samples:
            distances = cdist(sample.reshape(1, -1), self.synthetic_data, metric='euclidean')
            min_dist = np.min(distances)
            mean_dist = np.mean(distances)
            attack_features_out.append([min_dist, mean_dist])

        X = np.vstack([attack_features_in, attack_features_out])
        y = np.array([1] * n_real + [0] * n_real)  # 1 = member, 0 = non-member

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )

        # Train attack model
        attack_accuracies = []
        attack_aucs = []

        for i in range(n_shadow_models):
            clf = RandomForestClassifier(n_estimators=100, random_state=i)
            clf.fit(X_train, y_train)

            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, y_pred)
            auc = roc_auc_score(y_test, y_prob)

            attack_accuracies.append(accuracy)
            attack_aucs.append(auc)

        results = {
            'membership_inference_accuracy': float(np.mean(attack_accuracies)),
            'membership_inference_std': float(np.std(attack_accuracies)),
            'membership_inference_auc': float(np.mean(attack_aucs)),
            'privacy_score': float(1 - (np.mean(attack_accuracies) - 0.5) / 0.5)
        }

        # Interpretation
        if results['membership_inference_accuracy'] < 0.55:
            results['risk_level'] = 'LOW'
        elif results['membership_inference_accuracy'] < 0.65:
            results['risk_level'] = 'MEDIUM'
        else:
            results['risk_level'] = 'HIGH'

        self.results['membership_inference'] = results
        return results

    def attribute_inference_attack(self) -> Dict[str, float]:
        """
        Test if sensitive attributes can be inferred from synthetic data

        Returns:
            Dict with attribute inference results
        """
        if self.real_attributes is None:
            print("No sensitive attributes provided. Skipping attribute inference test.")
            return {'status': 'skipped', 'reason': 'No attributes provided'}

        print("Running attribute inference attack simulation...")

        # Train a model on synthetic data to predict attributes
        # Then test on real data

        # For synthetic data, we don't have ground truth attributes
        # So we infer them based on nearest real samples
        synthetic_attributes = []
        for sample in self.synthetic_data:
            distances = cdist(sample.reshape(1, -1), self.real_data, metric='euclidean')
            nearest_idx = np.argmin(distances)
            synthetic_attributes.append(self.real_attributes[nearest_idx])

        synthetic_attributes = np.array(synthetic_attributes)

        # Train on synthetic, test on real
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(self.synthetic_data, synthetic_attributes)

        # Predict on real data
        predicted_attributes = clf.predict(self.real_data)
        accuracy = accuracy_score(self.real_attributes, predicted_attributes)

        # Compare to baseline (predicting most common class)
        most_common = np.bincount(self.real_attributes.astype(int)).argmax()
        baseline_accuracy = np.mean(self.real_attributes == most_common)

        # Privacy leakage = how much better than random
        privacy_leakage = (accuracy - baseline_accuracy) / (1 - baseline_accuracy)

        results = {
            'attribute_inference_accuracy': float(accuracy),
            'baseline_accuracy': float(baseline_accuracy),
            'privacy_leakage': float(max(0, privacy_leakage)),
            'relative_risk': float(accuracy / baseline_accuracy)
        }

        if results['privacy_leakage'] < 0.1:
            results['risk_level'] = 'LOW'
        elif results['privacy_leakage'] < 0.3:
            results['risk_level'] = 'MEDIUM'
        else:
            results['risk_level'] = 'HIGH'

        self.results['attribute_inference'] = results
        return results

    def distance_to_closest_real(self) -> Dict[str, float]:
        """
        Analyze distances between synthetic and real samples

        Returns:
            Dict with distance analysis results
        """
        print("Analyzing distance to closest real samples...")

        # For each synthetic sample, find distance to closest real sample
        distances = cdist(self.synthetic_data, self.real_data, metric='euclidean')
        min_distances = np.min(distances, axis=1)

        # Statistics
        results = {
            'mean_min_distance': float(np.mean(min_distances)),
            'std_min_distance': float(np.std(min_distances)),
            'median_min_distance': float(np.median(min_distances)),
            'min_min_distance': float(np.min(min_distances)),
            'max_min_distance': float(np.max(min_distances)),
            '5th_percentile': float(np.percentile(min_distances, 5)),
            '95th_percentile': float(np.percentile(min_distances, 95))
        }

        # Check for exact matches or very close matches
        threshold = np.sqrt(self.real_data.shape[1]) * 0.1  # Adaptive threshold
        very_close = np.sum(min_distances < threshold)
        results['very_close_samples'] = int(very_close)
        results['very_close_percentage'] = float(very_close / len(self.synthetic_data))

        if results['very_close_percentage'] > 0.1:
            results['risk_level'] = 'HIGH - Possible memorization'
        elif results['very_close_percentage'] > 0.01:
            results['risk_level'] = 'MEDIUM'
        else:
            results['risk_level'] = 'LOW'

        self.results['distance_analysis'] = results
        return results

    def run_all_privacy_tests(self) -> Dict:
        """
        Run all privacy risk assessments

        Returns:
            Complete privacy assessment results
        """
        print("\n" + "=" * 60)
        print("Privacy Risk Assessment")
        print("=" * 60)

        self.membership_inference_attack()
        self.attribute_inference_attack()
        self.distance_to_closest_real()

        return self.results

    def generate_privacy_report(self, output_path: str = None) -> str:
        """
        Generate comprehensive privacy risk report

        Args:
            output_path: Path to save report

        Returns:
            Report text
        """
        if not self.results:
            self.run_all_privacy_tests()

        report = []
        report.append("=" * 60)
        report.append("PRIVACY RISK ASSESSMENT REPORT")
        report.append("=" * 60)

        # Overall risk
        overall_risk = 'LOW'
        risks = []

        # Membership Inference
        if 'membership_inference' in self.results:
            mi = self.results['membership_inference']
            report.append("\n1. MEMBERSHIP INFERENCE ATTACK")
            report.append(f"   Attack Accuracy: {mi['membership_inference_accuracy']:.2%}")
            report.append(f"   Attack AUC: {mi['membership_inference_auc']:.4f}")
            report.append(f"   Privacy Score: {mi['privacy_score']:.4f}")
            report.append(f"   Risk Level: {mi['risk_level']}")

            risks.append(mi['risk_level'])

            if mi['membership_inference_accuracy'] < 0.55:
                report.append("   Interpretation: EXCELLENT - Attack performs near random chance")
            elif mi['membership_inference_accuracy'] < 0.65:
                report.append("   Interpretation: ACCEPTABLE - Some privacy leakage")
            else:
                report.append("   Interpretation: CONCERNING - Significant privacy leakage")

        # Attribute Inference
        if 'attribute_inference' in self.results:
            ai = self.results['attribute_inference']
            report.append("\n2. ATTRIBUTE INFERENCE ATTACK")

            if 'status' in ai and ai['status'] == 'skipped':
                report.append("   Skipped: No sensitive attributes provided")
            else:
                report.append(f"   Inference Accuracy: {ai['attribute_inference_accuracy']:.2%}")
                report.append(f"   Baseline Accuracy: {ai['baseline_accuracy']:.2%}")
                report.append(f"   Privacy Leakage: {ai['privacy_leakage']:.4f}")
                report.append(f"   Risk Level: {ai['risk_level']}")
                risks.append(ai['risk_level'])

        # Distance Analysis
        if 'distance_analysis' in self.results:
            da = self.results['distance_analysis']
            report.append("\n3. DISTANCE TO REAL DATA ANALYSIS")
            report.append(f"   Mean Distance: {da['mean_min_distance']:.4f}")
            report.append(f"   Median Distance: {da['median_min_distance']:.4f}")
            report.append(f"   Very Close Samples: {da['very_close_percentage']:.2%}")
            report.append(f"   Risk Level: {da['risk_level']}")
            risks.append(da['risk_level'])

        # Overall Assessment
        report.append("\n" + "=" * 60)
        report.append("OVERALL PRIVACY ASSESSMENT")
        report.append("=" * 60)

        if 'HIGH' in risks:
            overall_risk = 'HIGH'
        elif 'MEDIUM' in risks:
            overall_risk = 'MEDIUM'

        report.append(f"Overall Risk Level: {overall_risk}")

        if overall_risk == 'LOW':
            report.append("\nConclusion: The synthetic data provides good privacy protection.")
            report.append("The data should be safe to share with third parties like GEDmatch.")
        elif overall_risk == 'MEDIUM':
            report.append("\nConclusion: Moderate privacy risks detected.")
            report.append("Consider increasing training diversity or adding noise.")
        else:
            report.append("\nConclusion: HIGH privacy risks detected!")
            report.append("Do NOT share this data without further privacy enhancements.")
            report.append("Consider using differential privacy during training.")

        report.append("\n" + "=" * 60)

        report_text = "\n".join(report)

        if output_path is None:
            output_path = os.path.join(config.EVALUATION_OUTPUT_DIR, "privacy_report.txt")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report_text)

        print(f"\nPrivacy report saved to {output_path}")
        return report_text


if __name__ == "__main__":
    print("Privacy Risk Assessment module ready.")
    print("Use: PrivacyRiskAssessor(real_snps, synthetic_snps).run_all_privacy_tests()")
