"""
GEDmatch compatibility module
Ensures synthetic data can be uploaded to GEDmatch and similar platforms
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Tuple
import re
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class GEDmatchValidator:
    """Validates and formats synthetic SNP data for GEDmatch compatibility"""

    # Valid chromosomes in 23andMe format
    VALID_CHROMOSOMES = [str(i) for i in range(1, 23)] + ['X', 'Y', 'MT']

    # Valid nucleotides
    VALID_NUCLEOTIDES = set('ACGT')

    # Invalid genotype patterns
    INVALID_GENOTYPES = {'--', 'DD', 'II', 'DI', 'ID', '00', 'NN'}

    def __init__(self):
        self.validation_results = {}

    def validate_23andme_file(self, filepath: str) -> Dict[str, any]:
        """
        Validate a 23andMe format file for GEDmatch compatibility

        Args:
            filepath: Path to 23andMe format file

        Returns:
            Validation results dictionary
        """
        results = {
            'valid': True,
            'errors': [],
            'warnings': [],
            'stats': {
                'total_snps': 0,
                'valid_snps': 0,
                'invalid_genotypes': 0,
                'missing_data': 0
            }
        }

        if not os.path.exists(filepath):
            results['valid'] = False
            results['errors'].append(f"File not found: {filepath}")
            return results

        with open(filepath, 'r') as f:
            lines = f.readlines()

        # Check header
        has_header = any(line.startswith('#') for line in lines[:10])
        if not has_header:
            results['warnings'].append("No header comments found (optional but recommended)")

        # Validate each SNP line
        data_lines = [l for l in lines if not l.startswith('#') and l.strip()]

        for line_num, line in enumerate(data_lines, 1):
            parts = line.strip().split('\t')

            if len(parts) != 4:
                results['errors'].append(f"Line {line_num}: Expected 4 columns, got {len(parts)}")
                results['valid'] = False
                continue

            rsid, chrom, pos, genotype = parts
            results['stats']['total_snps'] += 1

            # Validate rsid
            if not rsid.startswith('rs') and not rsid.startswith('i'):
                results['warnings'].append(f"Line {line_num}: Non-standard rsid format: {rsid}")

            # Validate chromosome
            if chrom not in self.VALID_CHROMOSOMES:
                results['errors'].append(f"Line {line_num}: Invalid chromosome: {chrom}")
                results['valid'] = False

            # Validate position
            try:
                pos_int = int(pos)
                if pos_int <= 0:
                    results['errors'].append(f"Line {line_num}: Invalid position: {pos}")
                    results['valid'] = False
            except ValueError:
                results['errors'].append(f"Line {line_num}: Non-numeric position: {pos}")
                results['valid'] = False

            # Validate genotype
            if genotype in self.INVALID_GENOTYPES:
                results['stats']['invalid_genotypes'] += 1
                results['stats']['missing_data'] += 1
            elif len(genotype) != 2:
                results['errors'].append(f"Line {line_num}: Invalid genotype length: {genotype}")
                results['valid'] = False
            else:
                # Check if valid nucleotides
                if not all(n in self.VALID_NUCLEOTIDES for n in genotype):
                    results['warnings'].append(
                        f"Line {line_num}: Non-standard genotype: {genotype}")
                else:
                    results['stats']['valid_snps'] += 1

        # Summary validation
        if results['stats']['valid_snps'] < 1000:
            results['warnings'].append(
                f"Low SNP count ({results['stats']['valid_snps']}). "
                "GEDmatch may not accept files with too few SNPs.")

        missing_rate = (results['stats']['missing_data'] /
                        max(results['stats']['total_snps'], 1))
        if missing_rate > 0.1:
            results['warnings'].append(
                f"High missing data rate: {missing_rate:.1%}")

        self.validation_results[filepath] = results
        return results

    def fix_common_issues(self, input_path: str, output_path: str) -> str:
        """
        Fix common issues in synthetic 23andMe file for better GEDmatch compatibility

        Args:
            input_path: Path to input file
            output_path: Path to save fixed file

        Returns:
            Path to fixed file
        """
        print(f"Fixing common issues in {input_path}...")

        with open(input_path, 'r') as f:
            lines = f.readlines()

        fixed_lines = []

        # Ensure proper header
        header_lines = [
            "# rsid\tchromosome\tposition\tgenotype\n",
            f"# Synthetic DNA Data - Generated {datetime.now().strftime('%Y-%m-%d')}\n",
            "# Compatible with GEDmatch and similar DNA analysis platforms\n",
            "#\n"
        ]
        fixed_lines.extend(header_lines)

        # Process data lines
        for line in lines:
            if line.startswith('#'):
                continue

            parts = line.strip().split('\t')
            if len(parts) != 4:
                continue

            rsid, chrom, pos, genotype = parts

            # Fix chromosome format
            chrom = chrom.replace('chr', '').upper()
            if chrom == '23':
                chrom = 'X'
            elif chrom == '24':
                chrom = 'Y'
            elif chrom == '25' or chrom == 'M':
                chrom = 'MT'

            # Fix genotype
            genotype = genotype.upper()
            if genotype in self.INVALID_GENOTYPES:
                # Replace missing with reference homozygous (GG as default)
                genotype = 'GG'

            # Ensure valid genotype
            if len(genotype) == 2 and all(n in self.VALID_NUCLEOTIDES for n in genotype):
                fixed_lines.append(f"{rsid}\t{chrom}\t{pos}\t{genotype}\n")

        # Write fixed file
        with open(output_path, 'w') as f:
            f.writelines(fixed_lines)

        print(f"Fixed file saved to {output_path}")
        return output_path

    def generate_compatibility_report(self, filepaths: List[str],
                                       output_dir: str = None) -> str:
        """
        Generate a comprehensive compatibility report for multiple files

        Args:
            filepaths: List of 23andMe files to validate
            output_dir: Directory to save report

        Returns:
            Report text
        """
        if output_dir is None:
            output_dir = config.EVALUATION_OUTPUT_DIR

        os.makedirs(output_dir, exist_ok=True)

        report = []
        report.append("=" * 70)
        report.append("GEDMATCH COMPATIBILITY REPORT")
        report.append("=" * 70)
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Files checked: {len(filepaths)}")
        report.append("")

        all_valid = True

        for filepath in filepaths:
            results = self.validate_23andme_file(filepath)

            report.append(f"\nFile: {Path(filepath).name}")
            report.append("-" * 50)

            if results['valid']:
                report.append("Status: VALID for GEDmatch")
            else:
                report.append("Status: INVALID - Needs fixing")
                all_valid = False

            # Statistics
            stats = results['stats']
            report.append(f"Total SNPs: {stats['total_snps']}")
            report.append(f"Valid SNPs: {stats['valid_snps']}")
            report.append(f"Missing/Invalid: {stats['invalid_genotypes']}")

            # Errors
            if results['errors']:
                report.append(f"\nErrors ({len(results['errors'])}):")
                for err in results['errors'][:5]:  # Show first 5
                    report.append(f"  - {err}")
                if len(results['errors']) > 5:
                    report.append(f"  ... and {len(results['errors'])-5} more")

            # Warnings
            if results['warnings']:
                report.append(f"\nWarnings ({len(results['warnings'])}):")
                for warn in results['warnings'][:5]:
                    report.append(f"  - {warn}")
                if len(results['warnings']) > 5:
                    report.append(f"  ... and {len(results['warnings'])-5} more")

        # Overall summary
        report.append("\n" + "=" * 70)
        report.append("SUMMARY")
        report.append("=" * 70)

        if all_valid:
            report.append("All files are compatible with GEDmatch!")
            report.append("\nYou can upload these files to:")
            report.append("  - GEDmatch Genesis (https://genesis.gedmatch.com/)")
            report.append("  - DNA.Land")
            report.append("  - Other 23andMe compatible platforms")
        else:
            report.append("Some files have compatibility issues.")
            report.append("Use the fix_common_issues() method to automatically fix them.")

        report.append("\n" + "=" * 70)

        # Save report
        report_text = "\n".join(report)
        report_path = os.path.join(output_dir, "gedmatch_compatibility_report.txt")

        with open(report_path, 'w') as f:
            f.write(report_text)

        print(f"Report saved to {report_path}")
        return report_text


def prepare_for_gedmatch(synthetic_files: List[str],
                          output_dir: str = None) -> List[str]:
    """
    Prepare synthetic SNP files for GEDmatch upload

    Args:
        synthetic_files: List of paths to synthetic 23andMe files
        output_dir: Directory for validated/fixed files

    Returns:
        List of paths to GEDmatch-ready files
    """
    if output_dir is None:
        output_dir = os.path.join(config.SYNTHETIC_OUTPUT_DIR, "gedmatch_ready")

    os.makedirs(output_dir, exist_ok=True)

    validator = GEDmatchValidator()
    ready_files = []

    print("Preparing files for GEDmatch...")

    for filepath in synthetic_files:
        results = validator.validate_23andme_file(filepath)
        filename = Path(filepath).name

        if results['valid'] and not results['warnings']:
            # File is already good, just copy
            output_path = os.path.join(output_dir, filename)
            with open(filepath, 'r') as f_in:
                with open(output_path, 'w') as f_out:
                    f_out.write(f_in.read())
            ready_files.append(output_path)
            print(f"  {filename}: Ready")
        else:
            # Fix common issues
            output_path = os.path.join(output_dir, f"fixed_{filename}")
            validator.fix_common_issues(filepath, output_path)
            ready_files.append(output_path)
            print(f"  {filename}: Fixed and ready")

    # Generate final report
    print("\nValidating fixed files...")
    report = validator.generate_compatibility_report(ready_files)
    print("\n" + report)

    return ready_files


if __name__ == "__main__":
    print("GEDmatch Export Module ready.")
    print("Use: prepare_for_gedmatch(synthetic_file_list)")
