import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model_3djit import JiT3D, JiT3DConfig


class Denoiser3DJiT(nn.Module):
    """
    3D JiT Flow-Matching Denoiser
    - latent x: (B, C_lat, D, H, W)
    - condition MRI: (B, C_cond, D, H, W)
    """

    def __init__(self, args):
        super().__init__()

        self.args = args
        self.device = args.device

        self.latent_channels = args.latent_channels
        self.cond_channels = args.cond_channels
        self.num_classes = args.num_classes

        in_ch = self.latent_channels + self.cond_channels

        # -----------------------------
        # JiT3D Config
        # -----------------------------
        cfg = JiT3DConfig(
            input_size=tuple(args.vol_size),       # (D, H, W)
            patch_size=tuple(args.patch_size),      # (pD, pH, pW)
            in_channels=in_ch,
            out_channels=self.latent_channels,
            hidden_size=args.hidden_size,
            depth=args.depth,
            num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio,
            attn_drop=args.attn_drop,
            proj_drop=args.proj_drop,
            num_classes=self.num_classes,
            extra_cond_dim=args.extra_cond_dim
        )

        self.net = JiT3D(cfg)

        # EMA
        self.ema_decay = getattr(args, "ema_decay", 0.9999)
        self.net_ema = copy.deepcopy(self.net).eval()
        for p in self.net_ema.parameters():
            p.requires_grad_(False)

    # =====================================================
    # EMA
    # =====================================================
    @torch.no_grad()
    def update_ema(self):
        for p_ema, p in zip(self.net_ema.parameters(), self.net.parameters()):
            p_ema.data.mul_(self.ema_decay).add_(p.data, alpha=1.0 - self.ema_decay)

    def get_ema_state_dict(self):
        return self.net_ema.state_dict()

    def load_ema_state_dict(self, state_dict):
        self.net_ema.load_state_dict(state_dict)

    # =====================================================
    # Training (Flow Matching)
    # =====================================================
    def forward(self, x, cond, labels, extra_cond=None):
        """
        x:      (B, C_lat, D, H, W)
        cond:   (B, C_cond, D, H, W)
        labels: (B,)
        """

        B = x.shape[0]
        device = x.device

        # sample t ~ U(0,1)
        t = torch.rand(B, device=device)
        t_view = t.view(B, 1, 1, 1, 1)

        # sample noise e
        e = torch.randn_like(x)

        # interpolate
        z = t_view * x + (1.0 - t_view) * e
        v_target = x - e

        # classifier-free guidance (training-time dropout)
        if self.training and self.args.cfg_dropout > 0:
            drop_mask = torch.rand(B, device=device) < self.args.cfg_dropout
            labels = labels.clone()
            labels[drop_mask] = self.num_classes  # null class

        # concat condition
        # print(z.shape)
        # print(cond.shape)
        z_in = torch.cat([z, cond], dim=1)

        # Flow matching directly predicts the velocity along the noise-to-data path.
        v_pred = self.net(z_in, t, labels, extra_cond=extra_cond)

        loss = F.mse_loss(v_pred, v_target, reduction="none")
        loss = loss.mean(dim=(1, 2, 3, 4)).mean()

        return loss

    # =====================================================
    # Sampling (ODE)
    # =====================================================
    @torch.no_grad()
    def generate(
        self,
        cond,
        labels=None,
        steps=50,
        guidance_scale=1.0,
        use_ema=True,
        method="euler",
        extra_cond=None
    ):
        """
        cond:   (B, C_cond, D, H, W)
        labels: ignored; sampling uses null labels.
        extra_cond: ignored; sampling uses zero-filled extra condition when configured.
        guidance_scale: ignored because sampling uses only the null-condition path.
        return: latent (B, C_lat, D, H, W)
        """

        net = self.net_ema if use_ema else self.net
        net.eval()

        B, _, D, H, W = cond.shape
        device = cond.device
        labels = torch.full((B,), self.num_classes, device=device, dtype=torch.long)
        extra_cond_dim = getattr(self.args, "extra_cond_dim", 0)
        extra_cond = (
            torch.zeros(B, extra_cond_dim, device=device, dtype=cond.dtype)
            if extra_cond_dim > 0
            else None
        )

        # initial noise
        z = torch.randn(
            B,
            self.latent_channels,
            D,
            H,
            W,
            device=device,
        )

        t_steps = torch.linspace(0, 1, steps + 1, device=device)

        for i in range(steps):
            t = t_steps[i]
            dt = t_steps[i + 1] - t

            t_batch = torch.full((B,), t, device=device)

            z_in = torch.cat([z, cond], dim=1)
            v = net(z_in, t_batch, labels, extra_cond=extra_cond)

            if method == "euler":
                z = z + v * dt
            elif method == "heun":
                z_euler = z + v * dt
                z_in_euler = torch.cat([z_euler, cond], dim=1)
                v2 = net(z_in_euler, t_batch + dt, labels, extra_cond=extra_cond)
                z = z + 0.5 * (v + v2) * dt
            else:
                raise ValueError(f"Unknown ODE method: {method}")

        return z
