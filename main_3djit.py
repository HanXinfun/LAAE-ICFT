import torch.nn as nn
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from torch import optim
from tqdm import tqdm
from utils import *


from dataset import *
import copy
import config
import csv

import warnings
warnings.filterwarnings("ignore")

# -----------------------------
# 3D JiT Flow Denoiser (Second stage replacement)
# -----------------------------
from types import SimpleNamespace
from JiT.denoiser_3djit import Denoiser3DJiT


from model_newaae import *

def train_AAE():
    # Use manifold AAE (latent adversarial) instead of image adversarial
    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))

    disc = LatentDiscriminator3D(latent_channels=config.latent_dim).to(config.device)
    opt_disc = optim.Adam(disc.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))

    average = 0

    for epoch in range(config.epochs):
        print("epoch:", epoch)

        lossfile = open("result/" + str(config.exp_aae) + "loss_curve.csv", 'a+', newline='')
        writer = csv.writer(lossfile)
        if epoch == 0:
            writer.writerow(["Epoch", "recon_loss", "disc_loss_epoch"])

        dataset = OneDataset(root_Abeta=config.whole_Abeta, task=config.train, stage="train")
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.numworker,
                            pin_memory=True, drop_last=True)
        loop = tqdm(loader, leave=True)
        length = dataset.length_dataset

        recon_loss_epoch = 0
        disc_loss_epoch = 0

        model.train()
        disc.train()

        for idx, (Abeta, name) in enumerate(loop):
            Abeta = np.expand_dims(Abeta, axis=1)
            Abeta = torch.tensor(Abeta).to(config.device).float()

            # -------------------------
            # Forward: reconstruction + latent code
            # -------------------------
            decoded_Abeta, z = model(Abeta)  # z is already projected onto manifold

            # Reconstruction loss (keep your L1, can add extra terms later)
            recon_loss = torch.abs(Abeta - decoded_Abeta).mean()

            # -------------------------
            # (1) Train latent discriminator Dz
            # -------------------------
            with torch.no_grad():
                z_fake = z.detach()
            z_real = sample_prior_like(z_fake, mode=config.manifold_mode)

            d_real = disc(z_real)
            d_fake = disc(z_fake)
            disc_loss = hinge_d_loss(d_real, d_fake)

            opt_disc.zero_grad()
            disc_loss.backward()
            opt_disc.step()

            # -------------------------
            # (2) Train encoder+decoder to (a) reconstruct, (b) fool Dz in latent space
            # -------------------------
            d_fake_for_g = disc(z)  # no detach
            g_adv = hinge_g_loss(d_fake_for_g)
            # print(recon_loss.item())
            # print(g_adv.item())
            loss = recon_loss * config.Lambda + g_adv * 0.01

            opt_model.zero_grad()
            loss.backward()
            opt_model.step()

            recon_loss_epoch += recon_loss
            disc_loss_epoch += disc_loss

        writer.writerow([epoch + 1, recon_loss_epoch.item() / length, disc_loss_epoch.item() / length])
        lossfile.close()

        # -------------------------
        # Validation (same as before: evaluate reconstruction quality)
        # -------------------------
        dataset = OneDataset(root_Abeta=config.whole_Abeta, task=config.validation, stage="validation")
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.numworker,
                            pin_memory=True, drop_last=True)
        loop = tqdm(loader, leave=True)
        length = dataset.length_dataset

        psnr_0 = 0
        ssim_0 = 0

        csvfile = open("result/" + str(config.exp_aae) + "validation.csv", 'a+', newline='')
        writer = csv.writer(csvfile)
        if epoch == 0:
            writer.writerow(['Epoch', 'PSNR', 'SSIM'])

        model.eval()
        with torch.no_grad():
            for idx, (Abeta, name) in enumerate(loop):
                Abeta = np.expand_dims(Abeta, axis=1)
                Abeta = torch.tensor(Abeta).to(config.device).float()

                decoded_Abeta, _ = model(Abeta)
                decoded_Abeta = torch.clamp(decoded_Abeta, 0, 1)

                psnr_val, ssim_val = batch_psnr_ssim_torchmetrics(Abeta, decoded_Abeta, data_range=1.0)
                psnr_0 += psnr_val
                ssim_0 += ssim_val

        average_epoch = psnr_0 / length + ssim_0 * 10 / length
        writer.writerow([epoch + 1, psnr_0 / length, ssim_0 / length])
        csvfile.close()

        # -------------------------
        # Test + Save checkpoint (same logic as before)
        # -------------------------
        if (average_epoch > average) or (epoch + 1) % 100 == 0:
            if average_epoch > average:
                average = average_epoch

            save_checkpoint(model, opt_model, filename=f"{config.CHECKPOINT_AAE}_epoch{epoch + 1}")

            dataset = OneDataset(root_Abeta=config.whole_Abeta, task=config.test, stage="test")
            loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.numworker,
                                pin_memory=True, drop_last=True)
            loop = tqdm(loader, leave=True)
            length = dataset.length_dataset

            psnr_0 = 0
            ssim_0 = 0

            csvfile = open("result/" + str(config.exp_aae) + "test.csv", 'a+', newline='')
            writer = csv.writer(csvfile)
            if epoch == 0:
                writer.writerow(['Epoch', 'PSNR', 'SSIM'])

            model.eval()
            with torch.no_grad():
                for idx, (Abeta, name) in enumerate(loop):
                    Abeta = np.expand_dims(Abeta, axis=1)
                    Abeta = torch.tensor(Abeta).to(config.device).float()

                    decoded_Abeta, _ = model(Abeta)
                    decoded_Abeta = torch.clamp(decoded_Abeta, 0, 1)

                    psnr_test, ssim_test = batch_psnr_ssim_torchmetrics(Abeta, decoded_Abeta, data_range=1.0)
                    psnr_0 += psnr_test
                    ssim_0 += ssim_test

            writer.writerow([epoch + 1, psnr_0 / length, ssim_0 / length])
            csvfile.close()


def encoding():
    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))

    load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)
    image = nib.load(config.path)

    dataset = OneDataset(root_Abeta=config.whole_Abeta, task=config.train, stage="Non")
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=config.numworker, pin_memory=True)
    loop = tqdm(loader, leave=True)

    for idx, (Abeta, name) in enumerate(loop):
        Abeta = np.expand_dims(Abeta, axis=1)
        Abeta = torch.tensor(Abeta)
        Abeta = Abeta.to(config.device)

        latent_Abeta = model.encode(Abeta)

        latent_Abeta = latent_Abeta.detach().cpu().numpy()
        latent_Abeta = np.squeeze(latent_Abeta)
        latent_Abeta = latent_Abeta.astype(np.float32)

        latent_Abeta = nib.Nifti1Image(latent_Abeta, image.affine)
        nib.save(latent_Abeta, config.latent_Abeta + str(name[0]))


def testAAE():
    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.9))
    load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)

    dataset = OneDataset(root_Abeta=config.whole_Abeta, task=config.test, stage="test")
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.numworker,
                        pin_memory=True, drop_last=True)
    loop = tqdm(loader, leave=True)
    length = dataset.length_dataset
    psnr_0 = 0
    ssim_0 = 0

    for idx, (Abeta, name) in enumerate(loop):
        Abeta = np.expand_dims(Abeta, axis=1)
        Abeta = torch.tensor(Abeta)
        Abeta = Abeta.to(config.device)

        decoded_Abeta,z = model(Abeta)
        decoded_Abeta = torch.clamp(decoded_Abeta, 0, 1)

        psnr_test, ssim_test = batch_psnr_ssim_torchmetrics(Abeta, decoded_Abeta, data_range=1.0)
        psnr_0 += psnr_test
        ssim_0 += ssim_test

    print(f"psnr: {psnr_0 / length}")
    print(f"ssim: {ssim_0 / length}")


def encoding_test():
    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))
    load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)

    image = nib.load(config.path)

    dataset = OneDataset(root_Abeta=config.whole_Abeta, task=config.test, stage="test")
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=config.numworker, pin_memory=True)
    loop = tqdm(loader, leave=True)

    for idx, (Abeta, name) in enumerate(loop):
        Abeta = np.expand_dims(Abeta, axis=1)
        Abeta = torch.tensor(Abeta)
        Abeta = Abeta.to(config.device)

        latent_Abeta = model.encoder(Abeta)
        latent_Abeta = latent_Abeta.detach().cpu().numpy()
        latent_Abeta = np.squeeze(latent_Abeta)
        latent_Abeta = latent_Abeta.astype(np.float32)

        latent_Abeta = nib.Nifti1Image(latent_Abeta, image.affine)
        nib.save(latent_Abeta, config.latent_Abeta + str(name[0]))


# ------------------------------------------------------------
# Second stage (replaced): JiT-3D Flow Matching
# ------------------------------------------------------------
def _build_jit_args_from_config():
    """
    Build args for Denoiser3DJiT.
    This must match fields used inside denoiser_3djit.py.
    """
    # Latent size is fixed in your original diffusion sample: (1, 28, 32, 28)
    vol_size = getattr(config, "latent_vol_size", (28, 32, 28))
    patch_size = getattr(config, "jit_patch_size", (4, 4, 4))

    # Class count is independent of the AAE latent channel count.
    num_classes = getattr(config, "num_classes", 4)

    # Training/sampling hyper-params
    cfg_dropout = getattr(config, "cfg_dropout", 0.1)
    guidance_scale = getattr(config, "guidance_scale", 1.0) # CFG（>1）会让采样更“锐”，但前期会更不稳定、更慢涨
    ode_steps = getattr(config, "jit_steps", 10)            
    ema_decay = getattr(config, "ema_decay", 0.9999)

    # JiT backbone hyper-params (can be overridden via config if you add them)
    depth = getattr(config, "jit_depth", 12)
    hidden_size = getattr(config, "jit_hidden_size", 384)   # 384/768
    num_heads = getattr(config, "jit_num_heads", 6)        # 6/12
    
    mlp_ratio = getattr(config, "jit_mlp_ratio", 4.0)
    attn_drop = getattr(config, "jit_attn_drop", 0.0)
    proj_drop = getattr(config, "jit_proj_drop", 0.0)

    args = SimpleNamespace(
        device=config.device,
        vol_size=tuple(vol_size),
        patch_size=tuple(patch_size),
        # 2:latent(1)+cond(1)  # newaae:4+4
        latent_channels=1,
        extra_cond_dim=config.extra_cond_dim,   #### hjx
        cond_channels=1,
        hidden_size=hidden_size,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        attn_drop=attn_drop,
        proj_drop=proj_drop,
        num_classes=num_classes,
        cfg_dropout=cfg_dropout,
        guidance_scale=guidance_scale,
        ode_steps=ode_steps,
        ema_decay=ema_decay,
    )
    return args



def _prepare_labels(label):
    """Convert scalar or one-hot labels to validated class indices."""
    label = torch.as_tensor(label, device=config.device)
    if label.ndim > 1:
        if label.shape[-1] == 1:
            label = label.squeeze(-1)
        elif label.shape[-1] == config.num_classes:
            label = torch.argmax(label, dim=-1)
        else:
            raise ValueError(f"Unsupported label shape: {tuple(label.shape)}")

    label = label.long().reshape(-1)
    if torch.any((label < 0) | (label >= config.num_classes)):
        raise ValueError(
            f"Labels must be in [0, {config.num_classes - 1}], got {label.tolist()}"
        )
    return label


def train_LDM():
    # Load first-stage AAE


    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))

    load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)

    # Build JiT-3D denoiser
    jit_args = _build_jit_args_from_config()
    denoiser = Denoiser3DJiT(jit_args).to(config.device)
    opt_denoiser = optim.AdamW(denoiser.parameters(), lr=config.learning_rate)

    average = 0.0
    min_loss = 1e18

    for epoch in range(config.epochs):
        lossfile = open("result/" + str(config.exp_ldm) + "loss_curve.csv", 'a+', newline='')
        writer = csv.writer(lossfile)
        if epoch == 0:
            writer.writerow(["Epoch", "FlowMSE_loss"])

        # -----------------------------
        # Train
        # -----------------------------
        dataset = TwoDataset(root_MRI=config.whole_MRI, root_Abeta=config.latent_Abeta,
                             task=config.train, stage="train")
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                            num_workers=config.numworker, pin_memory=True)
        loop = tqdm(loader, leave=True)
        length = dataset.length_dataset

        loss_epoch = 0.0

        denoiser.train()
        for idx, (MRI, latent_Abeta, name, label, cond_vec) in enumerate(loop):
            # Prepare tensors
            label = _prepare_labels(label)
            cond_vec = torch.tensor(cond_vec).to(config.device).squeeze(-1)


            MRI = np.expand_dims(MRI, axis=1)
            MRI = torch.tensor(MRI).to(config.device).float()

            latent_Abeta = np.expand_dims(latent_Abeta, axis=1)
            latent_Abeta = torch.tensor(latent_Abeta).to(config.device).float()

            # 🔥 核心：把 MRI encode 到 latent space
            with torch.no_grad():
                latent_MRI = model.encode(MRI)
            # latent_Abeta = latent_Abeta.squeeze(1)  # newaae
            # print(latent_Abeta.shape)   # [2, 1, 4, 28, 32, 28]
            # print(latent_MRI.shape)     # [2, 4, 28, 32, 28]
            loss = denoiser(latent_Abeta, latent_MRI, label, extra_cond=cond_vec)   # latent_Abeta 和 latent_MRI 之间学习


            opt_denoiser.zero_grad()
            loss.backward()
            opt_denoiser.step()

            # EMA update inside denoiser
            denoiser.update_ema()

            loss_epoch += loss.item()

        loss_epoch = loss_epoch / max(1, length)
        writer.writerow([epoch + 1, loss_epoch])
        lossfile.close()

        cur_loss = loss_epoch

        # -----------------------------
        # Validation (only when improved or periodic)
        # -----------------------------
        dataset = TwoDataset(root_MRI=config.whole_MRI, root_Abeta=config.whole_Abeta,
                             task=config.validation, stage="validation")
        loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                            num_workers=config.numworker, pin_memory=True)
        loop = tqdm(loader, leave=True)
        length = dataset.length_dataset
        psnr_0 = 0.0
        ssim_0 = 0.0

        csvfile = open("result/" + str(config.exp_ldm) + "validation.csv", 'a+', newline='')
        writer = csv.writer(csvfile)
        if epoch == 0:
            writer.writerow(['Epoch', 'PSNR', 'SSIM'])

        should_eval = (cur_loss < min_loss) or ((epoch + 1) % 100 == 0)
        if should_eval:
            if cur_loss < min_loss:
                min_loss = cur_loss

            denoiser.eval()
            with torch.no_grad():
                for idx, (MRI, Abeta, name, _label, _cond_vec) in enumerate(loop):

                    MRI = np.expand_dims(MRI, axis=1)
                    MRI = torch.tensor(MRI).to(config.device).float()

                    with torch.no_grad():
                        latent_MRI = model.encode(MRI)

                    sampled_latent = denoiser.generate(
                        cond=latent_MRI,
                        steps=jit_args.ode_steps,
                        guidance_scale=jit_args.guidance_scale,
                        use_ema=True
                    )


                    syn_Abeta = model.decoder(sampled_latent)
                    syn_Abeta = torch.clamp(syn_Abeta, 0, 1)

                    Abeta = Abeta.to(config.device).float()
                    psnr_val, ssim_val = batch_psnr_ssim_torchmetrics(Abeta, syn_Abeta, data_range=1.0)
                    psnr_0 += psnr_val
                    ssim_0 += ssim_val

            average_epoch = psnr_0 / length + ssim_0 * 10.0 / length
            writer.writerow([epoch + 1, psnr_0 / length, ssim_0 / length])
            csvfile.close()

            # -----------------------------
            # Test + Save checkpoint
            # -----------------------------
            is_best = average_epoch > average
            should_save = is_best or ((epoch + 1) % 100 == 0)
            if should_save:
                if is_best:
                    average = average_epoch

                # Save EMA network weights for stability
                # We save denoiser.net_ema (nn.Module) to be compatible with your utils.save_checkpoint signature.
                save_checkpoint(denoiser.net_ema, opt_denoiser, filename=f"{getattr(config, 'CHECKPOINT_JiT', 'checkpoint_jit')}_epoch{epoch + 1}")
                if is_best:
                    save_checkpoint(denoiser.net_ema, opt_denoiser, filename=config.CHECKPOINT_JiT)

                dataset = TwoDataset(root_MRI=config.whole_MRI, root_Abeta=config.whole_Abeta,
                                     task=config.test, stage="test")
                loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True,
                                    num_workers=config.numworker, pin_memory=True)
                loop = tqdm(loader, leave=True)
                length = dataset.length_dataset
                psnr_0 = 0.0
                ssim_0 = 0.0

                csvfile = open("result/" + str(config.exp_ldm) + "test.csv", 'a+', newline='')
                writer = csv.writer(csvfile)
                if epoch == 0:
                    writer.writerow(['Epoch', 'PSNR', 'SSIM'])

                denoiser.eval()
                with torch.no_grad():
                    for idx, (MRI, Abeta, name, _label, _cond_vec) in enumerate(loop):

                        MRI = np.expand_dims(MRI, axis=1)
                        MRI = torch.tensor(MRI).to(config.device).float()
                        with torch.no_grad():
                            latent_MRI = model.encode(MRI)
                            
                        sampled_latent = denoiser.generate(
                            cond=latent_MRI,
                            steps=jit_args.ode_steps,
                            guidance_scale=jit_args.guidance_scale,
                            use_ema=True,
                            method=getattr(config, "jit_ode_method", "euler")
                        )

                        syn_Abeta = model.decoder(sampled_latent)
                        syn_Abeta = torch.clamp(syn_Abeta, 0, 1)

                        Abeta = Abeta.to(config.device).float()
                        psnr_test, ssim_test = batch_psnr_ssim_torchmetrics(Abeta, syn_Abeta, data_range=1.0)
                        psnr_0 += psnr_test
                        ssim_0 += ssim_test

                writer.writerow([epoch + 1, psnr_0 / length, ssim_0 / length])
                csvfile.close()
        else:
            csvfile.close()



from torchmetrics.functional import peak_signal_noise_ratio, structural_similarity_index_measure


def batch_psnr_ssim_torchmetrics(gt: torch.Tensor, pred: torch.Tensor, data_range: float = 1.0):
    if gt.ndim == 4:
        gt = gt.unsqueeze(1)
    if pred.ndim == 4:
        pred = pred.unsqueeze(1)

    gt = gt.float()
    pred = pred.float()

    dims = tuple(range(1, pred.ndim))

    psnr_vals = peak_signal_noise_ratio(
        pred, gt,
        data_range=data_range,
        reduction='none',
        dim=dims
    )

    ssim_vals = structural_similarity_index_measure(
        pred, gt,
        data_range=data_range,
        reduction='none',
        gaussian_kernel=False,
        kernel_size=7,
    )

    psnr_sum = psnr_vals.sum().item()
    ssim_sum = ssim_vals.sum().item()
    return psnr_sum, ssim_sum




def testLDM():
    # Load first-stage AAE
    # model = AAE().to(config.device)
    # opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.9))
    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))
    load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)
    image = nib.load(config.path)

    gpus = config.gpus

    # Build JiT-3D denoiser
    jit_args = _build_jit_args_from_config()
    denoiser = Denoiser3DJiT(jit_args).to(config.device)
    opt_denoiser = optim.AdamW(denoiser.parameters(), lr=config.learning_rate)

    # Load EMA weights checkpoint into denoiser.net_ema (compat with your load_checkpoint)
    ckpt_path = getattr(config, "CHECKPOINT_JiT", "checkpoint_jit")
    load_checkpoint(ckpt_path, denoiser.net_ema, opt_denoiser, config.learning_rate)

    dataset = TwoDataset(root_MRI=config.whole_MRI, root_Abeta=config.whole_Abeta,
                            task=config.test, stage="test")
    loader = DataLoader(dataset, batch_size=1, shuffle=True,
                        num_workers=config.numworker, pin_memory=True)
    loop = tqdm(loader, leave=True)
    length = dataset.length_dataset
    psnr_0 = 0.0
    ssim_0 = 0.0

    with torch.no_grad():
        for idx, (MRI, Abeta, name, _label, _cond_vec) in enumerate(loop):

            MRI = np.expand_dims(MRI, axis=1)
            MRI = torch.tensor(MRI).to(config.device).float()
            
            with torch.no_grad():
                latent_MRI = model.encode(MRI)
                
            sampled_latent = denoiser.generate(
                cond=latent_MRI,
                steps=jit_args.ode_steps,
                guidance_scale=jit_args.guidance_scale,
                use_ema=True,
                method=getattr(config, "jit_ode_method", "euler")
            )

            syn_Abeta = model.decoder(sampled_latent)
            syn_Abeta = torch.clamp(syn_Abeta, 0, 1)

            Abeta = Abeta.to(config.device).float()
            psnr_test, ssim_test = batch_psnr_ssim_torchmetrics(Abeta, syn_Abeta, data_range=1.0)
            psnr_0 += psnr_test
            ssim_0 += ssim_test
            print(f"PID: {name} -> psnr: {psnr_test}")
            print(f"PID: {name} -> ssim: {ssim_test}")

    print(f"MEAN psnr: {psnr_0 / length}")
    print(f"MEAN ssim: {ssim_0 / length}")
            

from skimage import exposure
def generatation():
    
    # model = AAE().to(config.device)
    # opt_model = optim.Adam(model.parameters(),lr=config.learning_rate,betas=(0.5, 0.9))
    # load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)

    model = ManifoldAAE(manifold_mode=getattr(config, "manifold_mode", "sphere"),latent_channels=config.latent_dim).to(config.device)
    opt_model = optim.Adam(model.parameters(), lr=config.learning_rate, betas=(0.5, 0.999))
    load_checkpoint(config.CHECKPOINT_AAE, model, opt_model, config.learning_rate)

    image = nib.load(config.path)

    gpus = config.gpus

    # Build JiT-3D denoiser
    jit_args = _build_jit_args_from_config()
    denoiser = Denoiser3DJiT(jit_args).to(config.device)
    opt_denoiser = optim.AdamW(denoiser.parameters(), lr=config.learning_rate)

    # Load EMA weights checkpoint into denoiser.net_ema (compat with your load_checkpoint)
    ckpt_path = getattr(config, "CHECKPOINT_JiT", "checkpoint_jit")
    load_checkpoint(ckpt_path, denoiser.net_ema, opt_denoiser, config.learning_rate)


    dataset = TwoDataset(root_MRI=config.whole_MRI, root_Abeta=config.whole_MRI, task = config.test, stage = "test")
    loader = DataLoader(dataset,batch_size=1,shuffle=True,num_workers=config.numworker,pin_memory=True)
    loop = tqdm(loader, leave=True)

    denoiser.eval()
    model.eval()
    with torch.no_grad():
        for idx, (MRI, Abeta, name, _label, _cond_vec) in enumerate(loop):
    
            MRI = np.expand_dims(MRI, axis=1)
            MRI = torch.tensor(MRI).to(config.device).float()
            with torch.no_grad():
                latent_MRI = model.encode(MRI)
                
            sampled_latent = denoiser.generate(
                cond=latent_MRI,
                steps=jit_args.ode_steps,
                guidance_scale=jit_args.guidance_scale,
                use_ema=True,
                method=getattr(config, "jit_ode_method", "euler")
            )
            syn_Abeta = model.decoder(sampled_latent)
            
            # 处理预测结果 (Pred)
            syn_Abeta = torch.clamp(syn_Abeta, 0, 1)
            syn_Abeta = syn_Abeta.detach().cpu().numpy()            
            syn_Abeta = np.squeeze(syn_Abeta).astype(np.float32)
    
            # 1. 构建当前病人的原始 mri 文件路径
            current_mri_path = os.path.join(config.whole_MRI, str(name[0]))
            ref_img = nib.load(current_mri_path)
            current_affine = ref_img.affine
            current_header = ref_img.header

            # 2. 保存时使用正确的 Affine
            syn_Abeta_nii = nib.Nifti1Image(syn_Abeta, current_affine, header=current_header) 
            save_path = config.syn_Abeta + str(name[0])
            nib.save(syn_Abeta_nii, save_path)




if __name__ == '__main__':
    seed_torch()

    import argparse

    parser = argparse.ArgumentParser(description="AAE and LDM Model Pipeline")

    # 添加可选参数，使用 action='store_true' 表示如果命令行出现了该参数，则其值为 True
    parser.add_argument('--train_aae', action='store_true', help='Train the AAE model')
    parser.add_argument('--test_aae', action='store_true', help='Test the AAE model')
    parser.add_argument('--enc', action='store_true', help='Run encoding')
    parser.add_argument('--enc_test', action='store_true', help='Run encoding test')
    parser.add_argument('--train_ldm', action='store_true', help='Train the LDM model')
    parser.add_argument('--test_ldm', action='store_true', help='Test the LDM model')
    parser.add_argument('--gen', action='store_true', help='Generate images/data')

    args = parser.parse_args()

    # 根据参数逻辑调用函数
    if args.train_aae:
        print("Starting AAE training...")
        train_AAE()

    if args.test_aae:
        testAAE()

    if args.enc:
        encoding()

    if args.enc_test:
        encoding_test()

    if args.train_ldm:
        print("Starting LDM training...")
        train_LDM()

    if args.test_ldm:
        testLDM()

    if args.gen:
        print("Starting LDM generatation...")
        generatation()
