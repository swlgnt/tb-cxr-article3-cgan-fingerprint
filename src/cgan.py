"""Conditional GAN (artikel 3): CGAN standar dan CGAN teroptimasi (Wasserstein + SSIM + Perceptual).

Prinsip desain (tulis di bagian Metode):
  * BACKBONE SAMA dengan DCGAN artikel 1 (src/gan.py): generator upsampling nearest + konvolusi 3x3 +
    BatchNorm + ReLU; discriminator konvolusi stride-2 + LeakyReLU(0.2). DiffAugment dan EMA dipakai
    sama persis. Dengan begitu perbedaan antar-varian hanya berasal dari (i) kondisi kelas dan
    (ii) fungsi loss, bukan dari arsitektur.
  * Kondisi pada GENERATOR: vektor noise z dikonkatenasi dengan embedding label kelas (proposal,
    Gambar 4.3/4.4). Secara teknis: Generator DCGAN yang sama dengan input z_dim + emb_dim.
  * Kondisi pada DISCRIMINATOR (cgan.d_condition):
      projection : proyeksi kelas (Miyato & Koyama, 2018), standar untuk GAN kondisional modern.
      concat     : label one-hot sebagai kanal tambahan citra masukan (Loey dkk., 2020; Gambar 4.3).
  * Loss adversarial:
      bce     : non-saturating (Goodfellow dkk., 2014), sama dengan DCGAN artikel 1.
      wgan_gp : Wasserstein + gradient penalty (Gulrajani dkk., 2017). Critic TANPA BatchNorm (BatchNorm
                membuat gradient penalty per sampel tidak sah); diganti layer normalization
                (GroupNorm 1 grup), sesuai rekomendasi Gulrajani dkk. Hiperparameter optimizer mengikuti
                makalah aslinya (lr 1e-4, betas (0, 0.9), n_critic 5).
  * SSIM loss (Wang dkk., 2004): 1 - SSIM antara citra sintetis kelas y dan citra asli ACAK dari kelas
    yang sama di batch, dihitung pada resolusi rendah (cgan.aux.ssim_size, default 64 px) sehingga
    yang dijaga adalah tata letak anatomi kasar (luminansi, kontras, struktur), bukan tekstur halus.
    Pasangan acak yang berganti setiap langkah tidak mendorong generator menyalin satu citra tertentu;
    penjaga memorisasi tetap diterapkan saat memilih checkpoint.
  * Perceptual loss (Johnson dkk., 2016) memakai fitur VGG16 ImageNet. Mode default `gram` = bentuk
    style-reconstruction tanpa pasangan: rata-rata matriks Gram citra sintetis kelas y disamakan dengan
    rata-rata matriks Gram citra asli kelas y dalam batch (galat kuadrat relatif per lapisan, bebas skala). Mode `paired` = feature reconstruction (L1)
    terhadap citra asli acak sekelas. VGG16 SENGAJA berbeda dari Inception-v3 yang dipakai untuk
    FID/KID, agar generator tidak "dioptimalkan untuk metrik evaluasinya sendiri".
  * Efisiensi (v1.1, 29 Okt 2026, ditetapkan SEBELUM varian perceptual dilatih; alasan: memori RTX 3050 8 GB):
    VGG membaca citra 128 px (cgan.aux.perc_size) dalam float16 (perc_amp), dan bobot adaptif dihitung ulang
    tiap cgan.aux.adaptive_every langkah (nilai terakhir dipakai di antaranya).
  * Bobot SSIM & perceptual: `adaptive` (Esser dkk., 2021, "Taming Transformers"): pada setiap langkah,
    lambda = rasio x ||grad L_adv|| / ||grad L_aux|| terhadap bobot lapisan terakhir generator. Rasio
    (default 0.2) dapat ditafsirkan langsung: gradien regularisasi = 20% gradien adversarial. Cara ini
    tidak bergantung pada skala loss (BCE vs Wasserstein berbeda skala), sehingga satu nilai berlaku
    untuk semua varian tanpa penyetelan. Mode `fixed` memakai lambda tetap.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gan import Generator, _n_blocks, diff_augment, init_dcgan_weights


# ----------------------------------------------------------------------------- model
class CondGenerator(nn.Module):
    """Generator DCGAN artikel 1 dengan input [z, embedding(y)]."""

    def __init__(self, z_dim: int, img_size: int, base_ch: int, max_ch: int, upsample: str, n_classes: int,
                 emb_dim: int = 32):
        super().__init__()
        self.z_dim, self.n_classes, self.emb_dim = z_dim, n_classes, emb_dim
        self.emb = nn.Embedding(n_classes, emb_dim)
        self.net = Generator(z_dim + emb_dim, img_size, base_ch, max_ch, upsample)

    def forward(self, z, y):
        return self.net(torch.cat([z, self.emb(y)], 1))

    @property
    def last_layer_weight(self):
        return self.net.out[0].weight


def _norm(kind: str, ch: int) -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm2d(ch)
    if kind == "ln":
        return nn.GroupNorm(1, ch)  # layer normalization atas (C, H, W)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"d_norm tidak dikenal: {kind}")


class CondDiscriminator(nn.Module):
    """Discriminator DCGAN artikel 1 + kondisi kelas. norm='bn' identik dengan DCGAN (BN kecuali blok 1)."""

    def __init__(self, img_size: int, base_ch: int, max_ch: int, n_classes: int, condition: str = "projection",
                 norm: str = "bn"):
        super().__init__()
        if condition not in ("projection", "concat"):
            raise ValueError(f"d_condition tidak dikenal: {condition}")
        n = _n_blocks(img_size)
        chs = [min(base_ch * 2 ** i, max_ch) for i in range(n + 1)]
        self.condition, self.n_classes = condition, n_classes
        in_ch = 1 + (n_classes if condition == "concat" else 0)
        layers = [nn.Conv2d(in_ch, chs[0], 3, 1, 1), nn.LeakyReLU(0.2, True)]
        for i in range(n):
            layers += [nn.Conv2d(chs[i], chs[i + 1], 4, 2, 1, bias=(norm == "none"))]
            if i > 0:
                layers += [_norm(norm, chs[i + 1])]
            layers += [nn.LeakyReLU(0.2, True)]
        self.features = nn.Sequential(*layers)
        self.out = nn.Conv2d(chs[-1], 1, 4, 1, 0)
        if condition == "projection":
            self.embed = nn.Embedding(n_classes, chs[-1])

    def forward(self, x, y):
        if self.condition == "concat":
            maps = F.one_hot(y, self.n_classes).to(x.dtype)[:, :, None, None].expand(-1, -1, x.size(2), x.size(3))
            x = torch.cat([x, maps], 1)
        h = self.features(x)
        out = self.out(h).view(-1)
        if self.condition == "projection":
            out = out + (self.embed(y) * h.sum(dim=[2, 3])).sum(1)
        return out


def init_cgan_weights(m):
    init_dcgan_weights(m)
    if isinstance(m, nn.Embedding):
        nn.init.normal_(m.weight, 0.0, 0.02)


def build_models(gc: dict, cc: dict, variant: dict, n_classes: int):
    """gc = bagian `gan` (backbone), cc = bagian `cgan`, variant = cc['variants'][nama]."""
    lc = cc["losses"][variant["loss"]]
    G = CondGenerator(gc["z_dim"], gc["img_size"], gc["base_channels"], gc.get("max_channels", 512),
                      gc.get("upsample", "nearest"), n_classes, cc.get("emb_dim", 32))
    Dn = CondDiscriminator(gc["img_size"], gc["base_channels"], gc.get("max_channels", 512), n_classes,
                           cc.get("d_condition", "projection"), lc.get("d_norm", "bn"))
    G.apply(init_cgan_weights)
    Dn.apply(init_cgan_weights)
    return G, Dn


def load_generator(ck: dict, device) -> CondGenerator:
    """Bangun generator dari best_G.pt (semua pengaturan tersimpan di checkpoint)."""
    gc, cc = ck["gan_cfg"], ck["cgan_cfg"]
    G = CondGenerator(gc["z_dim"], gc["img_size"], gc["base_channels"], gc.get("max_channels", 512),
                      gc.get("upsample", "nearest"), len(ck["class_names"]), cc.get("emb_dim", 32)).to(device)
    G.load_state_dict(ck["G_ema"])
    return G.eval()


# ----------------------------------------------------------------------------- loss adversarial
def d_loss_bce(d_real, d_fake, real_label: float = 1.0):
    return (F.binary_cross_entropy_with_logits(d_real, torch.full_like(d_real, real_label))
            + F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake)))


def g_loss_bce(d_gen):
    return F.binary_cross_entropy_with_logits(d_gen, torch.ones_like(d_gen))


def gradient_penalty(D, x_real, x_fake, y):
    """Gulrajani dkk. (2017): (||grad_x D(x_hat, y)||_2 - 1)^2 pada interpolasi asli-sintetis sekelas."""
    eps = torch.rand(x_real.size(0), 1, 1, 1, device=x_real.device)
    xh = (eps * x_real + (1 - eps) * x_fake).requires_grad_(True)
    out = D(xh, y)
    g = torch.autograd.grad(out.sum(), xh, create_graph=True)[0]
    return ((g.flatten(1).norm(2, dim=1) - 1) ** 2).mean()


# ----------------------------------------------------------------------------- SSIM loss
def _gauss_window(size: int = 11, sigma: float = 1.5, device="cpu", dtype=torch.float32):
    g = torch.arange(size, dtype=dtype, device=device) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim_torch(a, b, size: int = 64):
    """SSIM per pasangan (terdiferensiasi). a, b: tensor [-1, 1], (N,1,H,W). Rumus sama dengan
    src/gan_eval.ssim_pairs (window Gaussian 11, sigma 1.5)."""
    a = F.interpolate((a + 1) / 2, size=(size, size), mode="area")
    b = F.interpolate((b + 1) / 2, size=(size, size), mode="area")
    w = _gauss_window(device=a.device, dtype=a.dtype)
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = F.conv2d(a, w), F.conv2d(b, w)
    saa = F.conv2d(a * a, w) - mu_a ** 2
    sbb = F.conv2d(b * b, w) - mu_b ** 2
    sab = F.conv2d(a * b, w) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return m.mean(dim=[1, 2, 3])


def ssim_loss(fake, ref, size: int = 64):
    return (1 - ssim_torch(fake, ref, size)).mean()


# ----------------------------------------------------------------------------- perceptual loss
_VGG_IDX = {"relu1_2": 3, "relu2_2": 8, "relu3_3": 15, "relu4_3": 22}


class VGGFeatures(nn.Module):
    """Fitur VGG16 (ImageNet) untuk perceptual loss. Bobot dibekukan. Masukan citra [-1, 1] 1 kanal."""

    def __init__(self, layers=("relu1_2", "relu2_2", "relu3_3"), weights: str = "imagenet"):
        super().__init__()
        import torchvision
        w = torchvision.models.VGG16_Weights.IMAGENET1K_V1 if weights == "imagenet" else None
        vgg = torchvision.models.vgg16(weights=w).features
        self.idx = sorted(_VGG_IDX[l] for l in layers)
        self.body = vgg[: self.idx[-1] + 1].eval()
        for p in self.body.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode: bool = True):  # selalu mode eval
        return super().train(False)

    def forward(self, x):
        x = ((x + 1) / 2).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.body):
            x = layer(x)
            if i in self.idx:
                feats.append(x)
        return feats


def _gram(f):
    b, c, h, w = f.shape
    f = f.reshape(b, c, h * w)
    return f @ f.transpose(1, 2) / (c * h * w)


def perceptual_loss(vgg: VGGFeatures, fake, real, y, mode: str = "gram", size: int | None = None, amp: bool = False):
    """gram  : per kelas, || mean Gram(fake_y) - mean Gram(real_y) ||^2 (tanpa pasangan)
       paired: L1 fitur fake_i vs real_i (real_i = citra asli acak dengan kelas sama).
    size: resolusi masukan VGG (None = resolusi asli; 128 = 4x lebih hemat memori/komputasi).
    amp : jalankan VGG dalam float16 (hanya di GPU); Gram & loss tetap dihitung dalam float32."""
    if size and fake.size(-1) != size:
        fake = F.interpolate(fake, size=(size, size), mode="area")
        real = F.interpolate(real, size=(size, size), mode="area")
    use_amp = bool(amp) and fake.is_cuda
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        ff = vgg(fake)
        with torch.no_grad():
            fr = vgg(real)
    ff, fr = [f.float() for f in ff], [f.float() for f in fr]
    if mode == "paired":
        return sum(F.l1_loss(a, b) for a, b in zip(ff, fr)) / len(ff)
    if mode != "gram":
        raise ValueError(f"perc_mode tidak dikenal: {mode}")
    loss, n = 0.0, 0
    for c in torch.unique(y):
        m = y == c
        for a, b in zip(ff, fr):
            gr = _gram(b[m]).mean(0)
            # galat relatif ||G_fake - G_real||^2 / ||G_real||^2: bebas skala fitur tiap lapisan
            loss = loss + ((_gram(a[m]).mean(0) - gr) ** 2).sum() / ((gr ** 2).sum() + 1e-12)
            n += 1
    return loss / max(n, 1)


def adaptive_weight(adv, aux, last_w, ratio: float, max_w: float = 1e6):
    """Esser dkk. (2021): lambda = ratio * ||dL_adv/dW|| / ||dL_aux/dW||, W = bobot lapisan terakhir G."""
    ga = torch.autograd.grad(adv, last_w, retain_graph=True)[0].norm()
    gx = torch.autograd.grad(aux, last_w, retain_graph=True)[0].norm()
    return (ratio * ga / (gx + 1e-8)).clamp(max=max_w).detach()


__all__ = ["CondGenerator", "CondDiscriminator", "build_models", "load_generator", "init_cgan_weights",
           "d_loss_bce", "g_loss_bce", "gradient_penalty", "ssim_torch", "ssim_loss", "VGGFeatures",
           "perceptual_loss", "adaptive_weight", "diff_augment"]
