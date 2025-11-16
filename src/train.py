"""
Training script for cWGAN-GP
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import os
import sys
from pathlib import Path
import json

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.models import ConditionalWGAN, compute_gradient_penalty
from src.preprocessing import SNPPreprocessor, create_label_encoder
from src.pca import SNPPCATransformer


class WGANTrainer:
    """Training handler for cWGAN-GP"""

    def __init__(self, model: ConditionalWGAN, pca_data: np.ndarray,
                 conditions: np.ndarray, batch_size: int = None,
                 n_critic: int = None, lambda_gp: float = None):
        """
        Args:
            model: ConditionalWGAN instance
            pca_data: PCA-transformed SNP data (n_samples, pca_dim)
            conditions: Condition labels (n_samples,)
            batch_size: Training batch size
            n_critic: Critic training iterations per generator iteration
            lambda_gp: Gradient penalty coefficient
        """
        self.model = model
        self.batch_size = batch_size or config.BATCH_SIZE
        self.n_critic = n_critic or config.N_CRITIC
        self.lambda_gp = lambda_gp or config.LAMBDA_GP

        # Create data loader
        tensor_data = torch.tensor(pca_data, dtype=torch.float32)
        tensor_conditions = torch.tensor(conditions, dtype=torch.long)
        dataset = TensorDataset(tensor_data, tensor_conditions)
        self.dataloader = DataLoader(dataset, batch_size=self.batch_size,
                                      shuffle=True, drop_last=True)

        # Training history
        self.history = {
            'g_loss': [],
            'c_loss': [],
            'wasserstein_distance': [],
            'gradient_penalty': []
        }

        # Early stopping
        self.best_w_distance = float('inf')
        self.patience_counter = 0

    def train_critic_step(self, real_data: torch.Tensor,
                          conditions: torch.Tensor) -> tuple:
        """Single critic training step"""
        batch_size = real_data.size(0)

        # Generate fake samples
        z = torch.randn(batch_size, self.model.latent_dim,
                       device=self.model.device)
        fake_data = self.model.generator(z, conditions).detach()

        # Critic scores
        real_score = self.model.critic(real_data, conditions)
        fake_score = self.model.critic(fake_data, conditions)

        # Gradient penalty
        gp = compute_gradient_penalty(self.model.critic, real_data, fake_data,
                                       conditions, self.model.device)

        # Critic loss (maximize E[C(real)] - E[C(fake)])
        # Equivalent to minimize -(E[C(real)] - E[C(fake)])
        c_loss = -(real_score.mean() - fake_score.mean()) + self.lambda_gp * gp

        # Update critic
        self.model.c_optimizer.zero_grad()
        c_loss.backward()
        self.model.c_optimizer.step()

        # Wasserstein distance estimate
        w_distance = (real_score.mean() - fake_score.mean()).item()

        return c_loss.item(), w_distance, gp.item()

    def train_generator_step(self, batch_size: int,
                             conditions: torch.Tensor) -> float:
        """Single generator training step"""
        # Generate fake samples
        z = torch.randn(batch_size, self.model.latent_dim,
                       device=self.model.device)
        fake_data = self.model.generator(z, conditions)

        # Generator loss (maximize E[C(fake)])
        # Equivalent to minimize -E[C(fake)]
        fake_score = self.model.critic(fake_data, conditions)
        g_loss = -fake_score.mean()

        # Update generator
        self.model.g_optimizer.zero_grad()
        g_loss.backward()
        self.model.g_optimizer.step()

        return g_loss.item()

    def train_epoch(self) -> dict:
        """Train for one epoch"""
        epoch_g_loss = []
        epoch_c_loss = []
        epoch_w_distance = []
        epoch_gp = []

        for batch_idx, (real_data, conditions) in enumerate(self.dataloader):
            real_data = real_data.to(self.model.device)
            conditions = conditions.to(self.model.device)

            # Train critic n_critic times
            for _ in range(self.n_critic):
                c_loss, w_dist, gp = self.train_critic_step(real_data, conditions)
                epoch_c_loss.append(c_loss)
                epoch_w_distance.append(w_dist)
                epoch_gp.append(gp)

            # Train generator once
            g_loss = self.train_generator_step(real_data.size(0), conditions)
            epoch_g_loss.append(g_loss)

        return {
            'g_loss': np.mean(epoch_g_loss),
            'c_loss': np.mean(epoch_c_loss),
            'w_distance': np.mean(epoch_w_distance),
            'gp': np.mean(epoch_gp)
        }

    def train(self, num_epochs: int = None, patience: int = None,
              save_path: str = None, verbose: bool = True) -> dict:
        """
        Full training loop with early stopping

        Args:
            num_epochs: Number of training epochs
            patience: Early stopping patience
            save_path: Path to save best model
            verbose: Print training progress

        Returns:
            Training history
        """
        num_epochs = num_epochs or config.NUM_EPOCHS
        patience = patience or config.EARLY_STOP_PATIENCE

        if save_path is None:
            save_path = os.path.join(config.MODEL_SAVE_DIR, 'best_model.pt')

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        print(f"Starting training for {num_epochs} epochs...")
        print(f"Batch size: {self.batch_size}, n_critic: {self.n_critic}")

        progress_bar = tqdm(range(num_epochs), disable=not verbose)

        for epoch in progress_bar:
            metrics = self.train_epoch()

            # Update history
            self.history['g_loss'].append(metrics['g_loss'])
            self.history['c_loss'].append(metrics['c_loss'])
            self.history['wasserstein_distance'].append(metrics['w_distance'])
            self.history['gradient_penalty'].append(metrics['gp'])

            # Update progress bar
            progress_bar.set_description(
                f"G_loss: {metrics['g_loss']:.4f} | "
                f"C_loss: {metrics['c_loss']:.4f} | "
                f"W_dist: {metrics['w_distance']:.4f}"
            )

            # Early stopping check
            if abs(metrics['w_distance']) < self.best_w_distance:
                self.best_w_distance = abs(metrics['w_distance'])
                self.patience_counter = 0
                # Save best model
                self.model.save(save_path)
            else:
                self.patience_counter += 1

            if self.patience_counter >= patience:
                print(f"\nEarly stopping at epoch {epoch + 1}")
                break

            # Periodic logging
            if verbose and (epoch + 1) % 100 == 0:
                print(f"\nEpoch {epoch + 1}/{num_epochs}")
                print(f"  Generator Loss: {metrics['g_loss']:.6f}")
                print(f"  Critic Loss: {metrics['c_loss']:.6f}")
                print(f"  Wasserstein Distance: {metrics['w_distance']:.6f}")
                print(f"  Gradient Penalty: {metrics['gp']:.6f}")

        # Save training history
        history_path = save_path.replace('.pt', '_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f)
        print(f"\nTraining history saved to {history_path}")

        return self.history


def train_wgan_pipeline(data_files: list, labels: list,
                        model_save_path: str = None,
                        num_epochs: int = None):
    """
    Complete training pipeline from raw 23andMe files to trained WGAN

    Args:
        data_files: List of paths to 23andMe files
        labels: Condition labels for each file
        model_save_path: Path to save the model
        num_epochs: Number of training epochs
    """
    print("=" * 60)
    print("SNP WGAN Training Pipeline")
    print("=" * 60)

    # Step 1: Preprocess data
    print("\n[1/4] Preprocessing SNP data...")
    preprocessor = SNPPreprocessor()
    snp_matrix, label_array, snp_list = preprocessor.load_multiple_samples(
        data_files, labels
    )

    # Handle missing values
    snp_matrix = preprocessor.handle_missing_values(snp_matrix, strategy='mode')
    print(f"SNP matrix shape: {snp_matrix.shape}")

    # Save SNP mapping
    preprocessor.save_mapping(config.SNP_MAPPING_FILE)

    # Encode labels
    label_to_id, id_to_label = create_label_encoder(labels)
    encoded_labels = np.array([label_to_id[l] for l in labels])
    num_conditions = len(label_to_id)
    print(f"Number of conditions: {num_conditions}")
    print(f"Label mapping: {label_to_id}")

    # Step 2: PCA transformation
    print("\n[2/4] Applying PCA transformation...")
    pca_transformer = SNPPCATransformer(
        variance_threshold=config.PCA_VARIANCE_THRESHOLD
    )
    pca_data = pca_transformer.fit_transform(snp_matrix.astype(float))
    pca_transformer.save()
    print(f"PCA data shape: {pca_data.shape}")

    # Step 3: Initialize WGAN
    print("\n[3/4] Initializing cWGAN-GP model...")
    model = ConditionalWGAN(
        pca_dim=pca_data.shape[1],
        num_conditions=num_conditions
    )

    # Step 4: Train
    print("\n[4/4] Training WGAN...")
    trainer = WGANTrainer(model, pca_data, encoded_labels)
    history = trainer.train(
        num_epochs=num_epochs,
        save_path=model_save_path
    )

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)

    return model, pca_transformer, preprocessor, label_to_id, history


if __name__ == "__main__":
    print("Training pipeline ready.")
    print("Use: train_wgan_pipeline(data_files, labels, num_epochs)")
