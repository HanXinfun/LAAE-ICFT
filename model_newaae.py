import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Basic blocks
# ----------------------------
class GroupNorm(nn.Module):
    def __init__(self, channels, num_groups=16):
        super().__init__()
        ng = min(num_groups, channels)
        self.gn = nn.GroupNorm(num_groups=ng, num_channels=channels, eps=1e-6, affine=True)

    def forward(self, x):
        return self.gn(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose3d(dim, dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv3d(dim, dim, kernel_size=4, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.block = nn.Sequential(
            GroupNorm(in_channels),
            nn.SiLU(),
            nn.Conv3d(in_channels, out_channels, 3, 1, 1),
            GroupNorm(out_channels),
            nn.SiLU(),
            nn.Conv3d(out_channels, out_channels, 3, 1, 1),
        )

        self.skip = nn.Identity()
        if in_channels != out_channels:
            self.skip = nn.Conv3d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x):
        return self.skip(x) + self.block(x)


# ----------------------------
# Manifold projection
# ----------------------------
class ManifoldProjection(nn.Module):
    """
    Project latent features to a manifold.

    Supported:
    - "sphere": unit hypersphere S^{d-1}, enforced per-voxel (channel-wise normalization)
    - "none": no projection (fallback)
    """
    def __init__(self, mode="sphere", eps=1e-8):
        super().__init__()
        self.mode = mode
        self.eps = eps

    def forward(self, z):
        if self.mode == "sphere":
            # Normalize along channel dimension: z / ||z||_2

            ### dim=4
            v = torch.tensor([1., 0., 0., 0.], device=z.device)
            v = v.view(1, 4, 1, 1, 1)

            norm = torch.sqrt(torch.sum(z*z, dim=1, keepdim=True) + 1e-8)
            z_norm = z / norm
            z_agg = torch.sum(z_norm * v, dim=1, keepdim=True)
            return z_agg
        elif self.mode == "none":
            return z
        else:
            raise ValueError(f"Unknown manifold mode: {self.mode}")


def sample_prior_like(z, mode="sphere"):
    """
    Sample a prior latent with the same shape as z.
    """
    if mode == "sphere":
        prior = torch.randn_like(z)
        norm = torch.sqrt(torch.sum(prior * prior, dim=1, keepdim=True) + 1e-8)
        prior = prior / norm
        return prior
    elif mode == "gaussian":
        return torch.randn_like(z)
    else:
        raise ValueError(f"Unknown prior mode: {mode}")


# ----------------------------
# Encoder / Decoder (3D)
# ----------------------------
class Encoder3D(nn.Module):
    def __init__(self, image_channels=1, latent_channels=4):
        super().__init__()
        ch = [16, 32, 64]
        num_res_blocks = 1

        layers = [nn.Conv3d(image_channels, ch[0], 3, 1, 1)]
        for i in range(len(ch) - 1):
            in_c = ch[i]
            out_c = ch[i + 1]
            for _ in range(num_res_blocks):
                layers.append(ResidualBlock(in_c, out_c))
                in_c = out_c
            # Downsample after each stage except the last stage
            layers.append(Downsample(out_c))

        layers.append(ResidualBlock(ch[-1], ch[-1]))
        layers.append(GroupNorm(ch[-1]))
        layers.append(nn.SiLU())
        layers.append(nn.Conv3d(ch[-1], latent_channels, 3, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class Decoder3D(nn.Module):
    def __init__(self, image_channels=1, latent_channels=4):
        super().__init__()
        ch = [64, 32, 16]
        num_res_blocks = 1

        layers = [
            nn.Conv3d(1, ch[0], 3, 1, 1),
            ResidualBlock(ch[0], ch[0]),
        ]

        in_c = ch[0]
        for i in range(len(ch)):
            out_c = ch[i]
            for _ in range(num_res_blocks):
                layers.append(ResidualBlock(in_c, out_c))
                in_c = out_c
            # Upsample after each stage except the last stage
            if i != len(ch) - 1:
                layers.append(Upsample(in_c))

        layers.append(GroupNorm(in_c))
        layers.append(nn.SiLU())
        layers.append(nn.Conv3d(in_c, image_channels, 3, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)


# ----------------------------
# Manifold AAE (latent adversarial)
# ----------------------------
class ManifoldAAE(nn.Module):
    """
    AAE with explicit manifold projection on latent z.
    """
    def __init__(self, image_channels=1, latent_channels=1, manifold_mode="sphere"):
        super().__init__()
        self.encoder = Encoder3D(image_channels=image_channels, latent_channels=latent_channels)
        self.decoder = Decoder3D(image_channels=image_channels, latent_channels=latent_channels)
        self.proj = ManifoldProjection(mode=manifold_mode)

    def encode(self, x):
        z = self.encoder(x)
        z = self.proj(z)
        return z

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        x_rec = self.decode(z)
        return x_rec, z


# ----------------------------
# Latent Discriminator (Patch-style)
# ----------------------------
class LatentDiscriminator3D(nn.Module):
    """
    Patch discriminator on latent z: (B, C, D, H, W) -> logits map.
    Use hinge loss or BCE outside.
    """
    def __init__(self, latent_channels=1, base_channels=16):
        super().__init__()
        c = base_channels
        self.net = nn.Sequential(
            nn.Conv3d(1, c, 3, 1, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(c, c * 2, 4, 2, 1, bias=False),
            nn.BatchNorm3d(c * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(c * 2, c * 4, 4, 2, 1, bias=False),
            nn.BatchNorm3d(c * 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv3d(c * 4, 1, 3, 1, 1),
        )

    def forward(self, z):
        return self.net(z)


# ----------------------------
# Loss helpers (hinge)
# ----------------------------
def hinge_d_loss(d_real, d_fake):
    loss_real = torch.mean(F.relu(1.0 - d_real))
    loss_fake = torch.mean(F.relu(1.0 + d_fake))
    return 0.5 * (loss_real + loss_fake)

def hinge_g_loss(d_fake):
    return -torch.mean(d_fake)
