"""
Configuration settings for SNP WGAN project
"""

# Data settings
DATA_RAW_DIR = "data/raw"
DATA_PROCESSED_DIR = "data/processed"
SNP_MAPPING_FILE = "data/processed/snp_mapping.pkl"

# PCA settings
PCA_VARIANCE_THRESHOLD = 0.90  # Retain 90% of variance
PCA_MODEL_PATH = "data/processed/pca_model.pkl"
SCALER_PATH = "data/processed/scaler.pkl"

# WGAN settings
LATENT_DIM = 50
CONDITION_DIM = 10  # Embedding dimension for conditions
HIDDEN_DIM = 256
NUM_LAYERS = 3

# Training settings
BATCH_SIZE = 16  # Small batch size for small dataset
LEARNING_RATE = 1e-4
BETA1 = 0.5
BETA2 = 0.9
N_CRITIC = 5  # Train critic 5 times per generator update
LAMBDA_GP = 10  # Gradient penalty coefficient
NUM_EPOCHS = 1000
EARLY_STOP_PATIENCE = 50

# Synthesis settings
DEFAULT_NUM_SYNTHETIC = 100

# Output settings
MODEL_SAVE_DIR = "models"
SYNTHETIC_OUTPUT_DIR = "data/synthetic"
EVALUATION_OUTPUT_DIR = "evaluation/results"

# Random seed for reproducibility
RANDOM_SEED = 42
