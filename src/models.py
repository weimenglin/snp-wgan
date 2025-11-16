"""
Conditional Wasserstein GAN with Gradient Penalty (cWGAN-GP) for SNP synthesis
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class Generator(nn.Module):
    """
    Generator network for cWGAN-GP
    Takes noise vector + condition embedding and outputs PCA representation
    """

    def __init__(self, latent_dim: int, condition_dim: int, output_dim: int,
                 hidden_dim: int = 256, num_layers: int = 3, num_conditions: int = 2):
        """
        Args:
            latent_dim: Dimension of noise vector z
            condition_dim: Dimension of condition embedding
            output_dim: Dimension of PCA representation
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            num_conditions: Number of distinct condition labels
        """
        super(Generator, self).__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.output_dim = output_dim

        # Condition embedding layer
        self.condition_embedding = nn.Embedding(num_conditions, condition_dim)

        # Build network layers
        layers = []
        input_dim = latent_dim + condition_dim

        for i in range(num_layers):
            output_size = hidden_dim if i < num_layers - 1 else output_dim
            layers.append(nn.Linear(input_dim if i == 0 else hidden_dim, output_size))

            if i < num_layers - 1:
                layers.append(nn.BatchNorm1d(output_size))
                layers.append(nn.LeakyReLU(0.2))

        self.network = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        """
        Generate synthetic PCA representation

        Args:
            z: Noise vector of shape (batch_size, latent_dim)
            conditions: Condition labels of shape (batch_size,)

        Returns:
            Generated PCA representation of shape (batch_size, output_dim)
        """
        # Embed conditions
        cond_emb = self.condition_embedding(conditions)

        # Concatenate noise and condition
        x = torch.cat([z, cond_emb], dim=1)

        # Generate output
        return self.network(x)


class Critic(nn.Module):
    """
    Critic (Discriminator) network for cWGAN-GP
    Takes PCA representation + condition and outputs realness score
    """

    def __init__(self, input_dim: int, condition_dim: int,
                 hidden_dim: int = 256, num_layers: int = 3, num_conditions: int = 2):
        """
        Args:
            input_dim: Dimension of PCA representation
            condition_dim: Dimension of condition embedding
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            num_conditions: Number of distinct condition labels
        """
        super(Critic, self).__init__()

        self.input_dim = input_dim
        self.condition_dim = condition_dim

        # Condition embedding layer
        self.condition_embedding = nn.Embedding(num_conditions, condition_dim)

        # Build network layers
        layers = []

        for i in range(num_layers):
            if i == 0:
                layers.append(nn.Linear(input_dim + condition_dim, hidden_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))

            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.LeakyReLU(0.2))
            layers.append(nn.Dropout(0.3))

        # Output layer (no activation for WGAN)
        layers.append(nn.Linear(hidden_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, conditions: torch.Tensor) -> torch.Tensor:
        """
        Evaluate realness of PCA representation

        Args:
            x: PCA representation of shape (batch_size, input_dim)
            conditions: Condition labels of shape (batch_size,)

        Returns:
            Realness score of shape (batch_size, 1)
        """
        # Embed conditions
        cond_emb = self.condition_embedding(conditions)

        # Concatenate input and condition
        combined = torch.cat([x, cond_emb], dim=1)

        # Return score
        return self.network(combined)


def compute_gradient_penalty(critic: Critic, real_samples: torch.Tensor,
                              fake_samples: torch.Tensor, conditions: torch.Tensor,
                              device: torch.device) -> torch.Tensor:
    """
    Compute gradient penalty for WGAN-GP

    Args:
        critic: Critic network
        real_samples: Real PCA representations
        fake_samples: Generated PCA representations
        conditions: Condition labels
        device: Computation device

    Returns:
        Gradient penalty value
    """
    batch_size = real_samples.size(0)

    # Random interpolation coefficient
    alpha = torch.rand(batch_size, 1, device=device)
    alpha = alpha.expand_as(real_samples)

    # Interpolate between real and fake samples
    interpolated = alpha * real_samples + (1 - alpha) * fake_samples
    interpolated.requires_grad_(True)

    # Calculate critic score
    d_interpolated = critic(interpolated, conditions)

    # Calculate gradients
    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    # Calculate gradient penalty
    gradients = gradients.view(batch_size, -1)
    gradient_norm = gradients.norm(2, dim=1)
    gradient_penalty = ((gradient_norm - 1) ** 2).mean()

    return gradient_penalty


class ConditionalWGAN:
    """
    Complete cWGAN-GP model wrapper
    """

    def __init__(self, pca_dim: int, num_conditions: int,
                 latent_dim: int = None, condition_dim: int = None,
                 hidden_dim: int = None, num_layers: int = None,
                 device: str = 'auto'):
        """
        Args:
            pca_dim: Dimension of PCA representation
            num_conditions: Number of distinct condition labels
            latent_dim: Noise vector dimension
            condition_dim: Condition embedding dimension
            hidden_dim: Hidden layer size
            num_layers: Number of layers
            device: 'cpu', 'cuda', or 'auto'
        """
        # Set defaults from config
        self.latent_dim = latent_dim or config.LATENT_DIM
        self.condition_dim = condition_dim or config.CONDITION_DIM
        self.hidden_dim = hidden_dim or config.HIDDEN_DIM
        self.num_layers = num_layers or config.NUM_LAYERS
        self.pca_dim = pca_dim
        self.num_conditions = num_conditions

        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        # Initialize networks
        self.generator = Generator(
            latent_dim=self.latent_dim,
            condition_dim=self.condition_dim,
            output_dim=pca_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_conditions=num_conditions
        ).to(self.device)

        self.critic = Critic(
            input_dim=pca_dim,
            condition_dim=self.condition_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            num_conditions=num_conditions
        ).to(self.device)

        # Initialize optimizers
        self.g_optimizer = torch.optim.Adam(
            self.generator.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )

        self.c_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )

    def generate(self, conditions: np.ndarray, num_samples: int = None) -> np.ndarray:
        """
        Generate synthetic PCA representations

        Args:
            conditions: Condition labels for each sample to generate
            num_samples: If provided, generates this many samples with random conditions

        Returns:
            Generated PCA representations as numpy array
        """
        self.generator.eval()

        with torch.no_grad():
            if num_samples is not None:
                # Generate samples with specified number, cycling through conditions
                conditions = np.tile(conditions, num_samples // len(conditions) + 1)[:num_samples]

            batch_size = len(conditions)
            z = torch.randn(batch_size, self.latent_dim, device=self.device)
            cond_tensor = torch.tensor(conditions, dtype=torch.long, device=self.device)

            fake_pca = self.generator(z, cond_tensor)

        self.generator.train()
        return fake_pca.cpu().numpy()

    def save(self, path: str):
        """Save model weights"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'generator_state_dict': self.generator.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'g_optimizer_state_dict': self.g_optimizer.state_dict(),
            'c_optimizer_state_dict': self.c_optimizer.state_dict(),
            'config': {
                'latent_dim': self.latent_dim,
                'condition_dim': self.condition_dim,
                'hidden_dim': self.hidden_dim,
                'num_layers': self.num_layers,
                'pca_dim': self.pca_dim,
                'num_conditions': self.num_conditions
            }
        }, path)
        print(f"Model saved to {path}")

    def load(self, path: str):
        """Load model weights"""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.g_optimizer.load_state_dict(checkpoint['g_optimizer_state_dict'])
        self.c_optimizer.load_state_dict(checkpoint['c_optimizer_state_dict'])
        print(f"Model loaded from {path}")


if __name__ == "__main__":
    # Test model architecture
    print("Testing cWGAN-GP architecture...")

    # Model parameters
    pca_dim = 50
    num_conditions = 3
    batch_size = 16

    # Initialize model
    model = ConditionalWGAN(pca_dim=pca_dim, num_conditions=num_conditions)

    # Test generator
    z = torch.randn(batch_size, model.latent_dim).to(model.device)
    conditions = torch.randint(0, num_conditions, (batch_size,)).to(model.device)

    fake_samples = model.generator(z, conditions)
    print(f"Generator output shape: {fake_samples.shape}")

    # Test critic
    score = model.critic(fake_samples, conditions)
    print(f"Critic output shape: {score.shape}")

    # Test gradient penalty
    real_samples = torch.randn(batch_size, pca_dim).to(model.device)
    gp = compute_gradient_penalty(model.critic, real_samples, fake_samples,
                                   conditions, model.device)
    print(f"Gradient penalty: {gp.item():.4f}")

    # Test generation
    test_conditions = np.array([0, 1, 2])
    generated = model.generate(test_conditions, num_samples=10)
    print(f"Generated samples shape: {generated.shape}")

    print("\nAll tests passed!")
