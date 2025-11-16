# SNP-WGAN: Synthetic Genetic Data Generation

Privacy-preserving synthetic SNP data generation using PCA dimensionality reduction and Conditional Wasserstein GAN with Gradient Penalty (cWGAN-GP).

## Features

- **23andMe Format Support**: Parse and generate 23andMe raw data format
- **PCA Dimensionality Reduction**: Automatic component selection preserving 90% variance
- **Conditional WGAN-GP**: Stable training with gradient penalty, supports population/phenotype conditioning
- **GEDmatch Compatibility**: Validated output format for third-party DNA analysis platforms
- **Comprehensive Validation**:
  - Allele frequency correlation analysis
  - Hardy-Weinberg equilibrium testing
  - Linkage disequilibrium pattern preservation
  - Membership inference attack simulation
  - Privacy risk assessment

## Installation

```bash
pip install -r requirements.txt
```

**Requirements**: PyTorch >= 2.0, NumPy, Pandas, Scikit-learn, SciPy, Matplotlib

## Quick Start

### 1. Create Demo Data
```bash
python main.py demo
```

### 2. Train Model
```bash
python main.py train --epochs 1000
```

### 3. Generate Synthetic Data
```bash
python main.py synthesize --num-samples 100
```

### 4. Interactive Analysis
```bash
jupyter notebook notebooks/analysis.ipynb
```

## Project Structure

```
wgan/
├── config.py                  # Hyperparameters
├── main.py                    # CLI entry point
├── src/
│   ├── preprocessing.py       # 23andMe data parsing
│   ├── pca.py                # PCA transformation
│   ├── models.py             # cWGAN-GP architecture
│   ├── train.py              # Training loop
│   ├── synthesize.py         # Data generation
│   └── utils.py              # Helper functions
├── evaluation/
│   ├── statistical_tests.py  # Quality validation
│   ├── privacy_tests.py      # Privacy risk assessment
│   └── gedmatch_export.py    # Format validation
├── data/
│   ├── raw/                  # Input 23andMe files
│   ├── processed/            # Preprocessed matrices
│   └── synthetic/            # Generated output
└── notebooks/
    └── analysis.ipynb        # Visualization & analysis
```

## Usage

### Training Pipeline

```python
from src.train import train_wgan_pipeline

model, pca, preprocessor, labels, history = train_wgan_pipeline(
    data_files=['sample1.txt', 'sample2.txt'],
    labels=['PopA', 'PopB'],
    num_epochs=1000
)
```

### Synthetic Data Generation

```python
from src.synthesize import SNPSynthesizer

synthesizer = SNPSynthesizer()
synthetic_snps = synthesizer.generate_synthetic_snps(
    conditions=np.array([0, 1, 0, 1]),
    num_samples=100
)
output_files = synthesizer.to_23andme_format(synthetic_snps)
```

### Validation

```python
from evaluation.statistical_tests import SyntheticDataValidator
from evaluation.privacy_tests import PrivacyRiskAssessor

# Statistical validation
validator = SyntheticDataValidator(real_data, synthetic_data)
report = validator.generate_report()

# Privacy assessment
assessor = PrivacyRiskAssessor(real_data, synthetic_data)
privacy_report = assessor.generate_privacy_report()
```

## Key Parameters (config.py)

| Parameter | Default | Description |
|-----------|---------|-------------|
| PCA_VARIANCE_THRESHOLD | 0.90 | Retained variance ratio |
| LATENT_DIM | 50 | Generator noise dimension |
| HIDDEN_DIM | 256 | Network hidden layer size |
| BATCH_SIZE | 16 | Training batch size |
| N_CRITIC | 5 | Critic updates per generator update |
| LAMBDA_GP | 10 | Gradient penalty coefficient |
| LEARNING_RATE | 1e-4 | Adam optimizer learning rate |

## Output Format

Generated files are compatible with:
- GEDmatch Genesis
- DNA.Land
- Other 23andMe-compatible platforms

Format:
```
# rsid    chromosome    position    genotype
rs123456  1            12345       AG
rs789012  1            67890       CC
```

## Validation Metrics

- **Allele Frequency Correlation**: > 0.95 (Excellent)
- **PCA Silhouette Score**: < 0.3 (Indistinguishable)
- **Membership Inference Accuracy**: < 55% (Low privacy risk)
- **LD Pattern Correlation**: > 0.8 (Preserved)

## License

MIT License
