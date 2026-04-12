import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import numpy as np

from utils.utils import rgb2gray
from torch.cuda.amp import autocast
from utils.distances import l1, abs_robust_loss


class UnflowPhotometricLoss(object):
    def __init__(self, args):
        self.ssim_w = 0.85
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def SSIM(self, x, y, mu_x=None, mu_x_sq=None):

        if mu_x == None:
            mu_x = nn.AvgPool2d(3, 1)(x)
            mu_x_sq = torch.pow(mu_x, 2)
        mu_y = nn.AvgPool2d(3, 1)(y.flatten(end_dim=-4))
        mu_x_mu_y = mu_x * mu_y
        mu_y_sq = mu_y.pow(2)

        sigma_x = nn.AvgPool2d(3, 1)(x * x) - mu_x_sq
        sigma_y = nn.AvgPool2d(3, 1)(y * y) - mu_y_sq
        sigma_xy = nn.AvgPool2d(3, 1)(x * y) - mu_x_mu_y

        SSIM_n = (2 * mu_x_mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x_sq + mu_y_sq + self.C1) * (sigma_x + sigma_y + self.C2)
        SSIM = SSIM_n / SSIM_d

        SSIM_img = torch.clamp((1 - SSIM) / 2, 0, 1)

        return F.pad(SSIM_img, pad=(1, 1, 1, 1), mode='constant', value=0)

    def __call__(self, image_1, image_2, im1_avg=None, im1_avg_sq=None):
        if self.ssim_w > 0 and self.ssim_w < 1:
            loss = (self.ssim_w * self.SSIM(image_1, image_2, im1_avg, im1_avg_sq) + (1 - self.ssim_w) * l1(
                image_1 - image_2)).mean(dim=1, keepdim=True)
        elif self.ssim_w == 0:
            loss = l1(image_1 - image_2).mean(dim=1, keepdim=True)
        elif self.ssim_w == 1:
            loss = self.SSIM(image_1, image_2, im1_avg, im1_avg_sq).mean(dim=1, keepdim=True)
        else:
            raise ValueError('ssim_w should be in the intervalle (0,1)')
        return loss
    

class SSIM(object):
    def __init__(self):
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def __call__(self, x, y):
        b, s, c, h, w = x.shape 
        x = x.view(b * s, c, h, w)
        y = y.view(b * s, c, h, w)
        mu_x = nn.AvgPool2d(3, 1)(x)
        mu_y = nn.AvgPool2d(3, 1)(y)
        mu_x_mu_y = mu_x * mu_y
        mu_x_sq = mu_x.pow(2)
        mu_y_sq = mu_y.pow(2)

        sigma_x = nn.AvgPool2d(3, 1)(x * x) - mu_x_sq
        sigma_y = nn.AvgPool2d(3, 1)(y * y) - mu_y_sq
        sigma_xy = nn.AvgPool2d(3, 1)(x * y) - mu_x_mu_y

        SSIM_n = (2 * mu_x_mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x_sq + mu_y_sq + self.C1) * (sigma_x + sigma_y + self.C2)
        SSIM = SSIM_n / SSIM_d
        
        SSIM_img = torch.clamp((1 - SSIM) / 2, 0, 1)
        
        return SSIM_img.mean()


class CensusTransform(nn.Module):
    def __init__(self):
        super(CensusTransform, self).__init__()
        self.patch_size = 7
        self.patch_size_g = 5
        self.num_pix_per_patch = self.patch_size ** 2
        self.pad_size = self.patch_size // 2
        self.pad_size_g = self.patch_size_g // 2
        self.conv2d = nn.Unfold(self.patch_size, padding=self.pad_size)
        self.conv2d_g = nn.Unfold(self.patch_size_g, padding=self.pad_size_g)
        # self.conv2d = nn.Conv2d(1, self.patch_size**2, self.patch_size, padding=self.pad_size, padding_mode='zeros', bias=False)
        # kernel = torch.eye(self.patch_size ** 2).view(self.patch_size, self.patch_size, 1, self.patch_size * self.patch_size).permute(3, 2, 1, 0)
        # self.conv2d.weight = nn.Parameter(kernel, requires_grad=False)

    def get_neighbors(self, x):
        dims = x.size()
        return self.conv2d(x.view(-1, *dims[-3:])).view(*dims[:-3], -1, *dims[-2:])
    def get_neighbors_g(self, x):
        dims = x.size()
        return self.conv2d_g(x.view(-1, *dims[-3:])).view(*dims[:-3], -1, *dims[-2:])

    def census(self, img):
        intensities = rgb2gray(img)
        neighbors = self.get_neighbors(intensities)
        diff = neighbors - intensities
        diff_norm = diff / (.81 + diff ** 2) ** 0.5
        return diff_norm

    '''def census(self, img):
        intensities = rgb2gray(img)
        neighbors = self.get_neighbors(intensities)
        with torch.no_grad():
            intensities = self.gaussian_center(intensities)
        diff = neighbors - intensities
        diff_norm = diff / (.81 + diff ** 2) ** 0.5
        return diff_norm


    def gaussian_center(self, img, sigma=0.1):
        neighbors = self.get_neighbors_g(img)
        input_shape = neighbors.shape

        if len(input_shape) == 5:
            b, c, size, h, w = input_shape
        elif len(input_shape) == 6:
            b, c, t, size, h, w = input_shape
        else:
            raise ValueError("Input shape not supported. Expected [1, 2, 49, 368, 496] or [1, 2, 12, 49, 368, 496].")

        size_2d = int(size ** 0.5)
        x, y = torch.meshgrid(
            torch.arange(size_2d, device=neighbors.device) - size_2d // 2,
            torch.arange(size_2d, device=neighbors.device) - size_2d // 2
        )
        kernel = torch.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
        kernel /= kernel.sum()

        if len(input_shape) == 5:
                kernel = kernel.view(1, 1, size, 1, 1)
        elif len(input_shape) == 6:
                kernel = kernel.view(1, 1, 1, size, 1, 1)
        weighted_sum = (neighbors * kernel).sum(dim=-3, keepdim=True)
        return weighted_sum

    def forward(self, x):
        return self.census(x)'''


class CensusLoss(CensusTransform):
    def __init__(self, args):
        super(CensusLoss, self).__init__()
        self.args = args
        self.sequence_weights = args.sequence_weight ** torch.arange(args.iters, dtype=torch.float, device=torch.device(
            'cuda:' + str(args.gpu))).unsqueeze(0).unsqueeze(1)
        self.compute_loss = self.compute_loss_sequential if args.sequentially else self.compute_loss_parallel

    def soft_hamming(self, x, y, mask, thresh=.1):
        sq_dist = (x - y) ** 2
        soft_thresh_dist = sq_dist / (thresh + sq_dist)
        return soft_thresh_dist.sum(-3, keepdims=True), self.zero_mask_border(mask)

    def zero_mask_border(self, mask):
        """Used to ignore border effects from census_transform."""
        mask = mask[..., self.pad_size:-self.pad_size, self.pad_size:-self.pad_size]
        return F.pad(mask, (self.pad_size, self.pad_size, self.pad_size, self.pad_size))

    def compute_loss_sequential(self, census_ims, ims_warp, masks):
        census_ims_warps = self.census(ims_warp)
        hamming, masks = self.soft_hamming(census_ims, census_ims_warps, masks)
        diff = (abs_robust_loss(hamming) * masks).sum((-3, -2, -1)) / (masks.sum((-3, -2, -1)) + 1e-5)
        return diff.mean()

    def compute_loss_parallel(self, ims, ims_warp, masks):
        census_ims = self.census(ims)
        census_ims_warps = self.census(ims_warp)
        hamming, masks = self.soft_hamming(census_ims.unsqueeze(-4), census_ims_warps, masks)
        diff = (abs_robust_loss(hamming) * masks).sum((-3, -2, -1)) / (masks.sum((-3, -2, -1)) + 1e-5)
        return (diff * self.sequence_weights).sum(-1).mean()

    def forward(self, ims, ims_warps, mask, covs=None):
        return self.compute_loss(ims, ims_warps, mask)


class PhotometricLoss(nn.Module):
    def __init__(self, args):
        super(PhotometricLoss, self).__init__()
        self.args = args
        if args.census_weight_flow > 0.:
            self.census_transform = CensusTransform()
            self.census_loss = CensusLoss(args)
        if self.args.ssim_weight_flow > 0.:
            self.ssim = SSIM()


class PhotometricLossCorrec(PhotometricLoss):
    def __init__(self, args):
        super().__init__(args)

    def forward(self, ims, ims_warp, masks):
        loss = torch.tensor(0.0, device=torch.device('cuda'))

        # Apply requiered transformations on unwarped images
        if self.args.l1_weight_correc > 0. or self.args.ssim_weight_correc > 0.:
            ims_norm = ims / 255

        if self.args.census_weight_correc > 0.:
            census_ims = self.census_transform(ims)

        if self.args.ssim_weight_correc > 0.:
            ims_avg = nn.AvgPool2d(3, 1)(ims_norm.flatten(end_dim=-4))
            ims_avg_sq = torch.pow(ims_avg, 2)

        # Applying photometric losses
        if self.args.census_weight_correc > 0.:
            loss += self.args.census_weight_correc * self.census_loss(census_ims, ims_warp, masks)

        if self.args.ssim_weight_correc > 0.:
            loss += self.args.ssim_weight_correc * self.ssim(ims_norm, ims_warp / 255, ims_avg, ims_avg_sq)

        if self.args.l1_weight_correc > 0.:
            loss += self.args.l1_weight_correc * (
                        (torch.norm(ims_norm - ims_warp / 255, p=1, dim=-3, keepdim=True) * masks).sum(
                            (-3, -2, -1)) / masks.sum((-3, -2, -1))).mean()

        return loss


class PhotometricLossSequential(PhotometricLoss):
    def __init__(self, args):
        super(PhotometricLossSequential, self).__init__(args)

    def forward(self, example, outputs):
        loss = torch.tensor(0.0, device=torch.device('cuda'))

        # Apply requiered transformations on unwarped images
        ims = example['ims']
        ims_norm = ims / 255

        if self.args.census_weight_flow > 0.:
            census_ims = self.census_transform(ims)

        if self.args.ssim_weight_flow > 0.:
            ims_avg = nn.AvgPool2d(3, 1)(ims_norm.flatten(end_dim=-4))
            ims_avg_sq = torch.pow(ims_avg, 2)

        for i in range(self.args.iters):
            current_seq_weight = self.args.sequence_weight ** i

            # Applying photometric losses
            if self.args.census_weight_flow > 0.:
                loss += self.args.census_weight_flow * current_seq_weight * self.census_loss(census_ims,
                                                                                             example['ims_warp'][:, :,
                                                                                             i],
                                                                                             outputs['masks'][:, :, i])

            if self.args.ssim_weight_flow > 0.:
                loss += self.args.ssim_weight_flow * current_seq_weight * self.ssim(ims_norm,
                                                                                    example['ims_warp'][:, :, i] / 255,
                                                                                    ims_avg, ims_avg_sq)

            if self.args.l1_weight_flow > 0.:
                loss += self.args.l1_weight_flow * current_seq_weight * ((torch.norm(
                    ims_norm - example['ims_warp'][:, :, i] / 255, p=1, dim=-3, keepdim=True) * outputs['masks'][:, :,
                                                                                                i]).sum((-3, -2, -1)) /
                                                                         outputs['masks'].sum((-3, -2, -1))).mean()

        return loss


class PhotometricLossParallel(PhotometricLoss):
    def __init__(self, args):
        super(PhotometricLossParallel, self).__init__(args)
        self.args = args
        self.sequence_weights = args.sequence_weight ** torch.arange(
            args.iters, dtype=torch.float,
            device=torch.device('cuda:' + str(args.gpu))
        ).unsqueeze(0).unsqueeze(1)
        self.args.tac_ad_weight_max = 1.0


        self.local_entropy = LocalEntropy(kernel_size=7, num_bins=32, temperature=1.0, gaussian_kernel_size=3, gaussian_sigma=0.5)

        self.register_buffer(
            'rgb2gray', torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        )

    def update_tac_ad_weight(self, total_step):
        fade_steps = int(0.04 * self.args.num_steps)
        fade_start = self.args.selfsup_starting_step - fade_steps

        if total_step < fade_start:
            self.tac_ad_weight = self.args.tac_ad_weight_max
        elif total_step < self.args.selfsup_starting_step:
            self.tac_ad_weight = self.args.tac_ad_weight_max * (
                1.0 - (total_step - fade_start) / fade_steps
            )
        else:
            self.tac_ad_weight = 0.0

    def compute_entropy_map(self, ims: torch.Tensor) -> torch.Tensor:
        """
        Compute local entropy spatial attention weight map.

        Parameters
        ----------
        ims : Tensor, shape (B, 2, C, H, W)
            RGB image pairs, pixel values [0, 255]

        Returns
        -------
        entropy_map : Tensor, shape (B, 2, 1, H, W)
            Entropy weight map after independent Softmax normalization for each image
        """
        B, T, C, H, W = ims.shape

        ims_flat = ims.reshape(B * T, C, H, W).float()

        if C == 3:
            gray = (ims_flat * self.rgb2gray).sum(dim=1, keepdim=True)
        else:
            gray = ims_flat


        gray_bhwc = gray.permute(0, 2, 3, 1)

        entropy = self.local_entropy(gray_bhwc)

        return entropy.permute(0, 3, 1, 2).reshape(B, T, 1, H, W)

    def forward(self, example, outputs, total_step):
        self.update_tac_ad_weight(total_step)
        l1_weight = self.args.l1_weight_flow * self.tac_ad_weight
        loss = torch.tensor(0.0, device=torch.device('cuda'))
        if l1_weight > 0.:
            entropy_map = self.compute_entropy_map(example['ims'])
        

        # Applying photometric losses
        if self.args.census_weight_flow > 0.:
            loss += self.args.census_weight_flow * self.census_loss(
                example['ims'], example['ims_warp'], outputs['masks']
            )

        if self.args.ssim_weight_flow > 0.:
            raise NotImplementedError
        
        if l1_weight > 0.:
            n_iters = example['ims_warp'].shape[2]
            entropy_map = entropy_map.unsqueeze(2)
            weighted_mask = outputs['masks'] * entropy_map

            loss += l1_weight * (
                self.sequence_weights * (
                    (chabonnier_loss(
                        (example['ims'].unsqueeze(2).expand(-1, -1, n_iters, -1, -1, -1) - example['ims_warp']) / 255
                    ).sum(dim=-3, keepdim=True) * weighted_mask).sum((-3, -2, -1))
                    / weighted_mask.sum((-3, -2, -1))
                )
            ).sum(-1).mean()

        return loss


def chabonnier_loss(x, eps=1e-5):
    return torch.sqrt(x ** 2 + eps ** 2)


class LocalEntropy(nn.Module):

    def __init__(
        self,
        kernel_size: int = 7,
        num_bins: int = 32,
        temperature: float = 1.0,
        gaussian_kernel_size: int = None,
        gaussian_sigma: float = 1.0,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.radius = kernel_size // 2
        self.num_bins = num_bins
        self.window_size = kernel_size * kernel_size
        self.temperature = temperature
        self.use_gaussian = gaussian_kernel_size is not None

        lut = torch.zeros(self.window_size + 1)
        for k in range(1, self.window_size + 1):
            p = k / self.window_size
            lut[k] = -p * math.log2(p)
        self.register_buffer('lut', lut)

        # Build Gaussian kernel
        if self.use_gaussian:
            assert gaussian_kernel_size % 2 == 1, "error: gaussian_kernel_size must be odd"
            ax = torch.arange(gaussian_kernel_size, dtype=torch.float32) - gaussian_kernel_size // 2
            xx, yy = torch.meshgrid(ax, ax, indexing='ij')
            g = torch.exp(-(xx ** 2 + yy ** 2) / (2.0 * gaussian_sigma ** 2))
            g = g / g.sum()
            self.register_buffer('gaussian_kernel', g.unsqueeze(0).unsqueeze(0))
            self.gaussian_pad = gaussian_kernel_size // 2

    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        if img.ndim == 3:
            img = img.unsqueeze(-1)
        B, H, W, C = img.shape
        assert C == 1, f"Only single-channel grayscale images are supported, current C={C}"
        device = img.device

        x = img.permute(0, 3, 1, 2).float()

        # Gaussian filtering: spatial smoothing on grayscale image before quantization and entropy calculation
        if self.use_gaussian:
            x = F.pad(x, [self.gaussian_pad] * 4, mode='replicate')
            x = F.conv2d(x, self.gaussian_kernel)

        r = self.radius
        x_pad = F.pad(x, [r, r, r, r], mode='replicate')
        x_q = (x_pad * self.num_bins / 256.0).long().clamp(0, self.num_bins - 1)

        patches = F.unfold(x_q.float(), self.kernel_size).long()
        N = H * W
        patches_flat = patches.permute(0, 2, 1).reshape(B * N, -1)

        hist = torch.zeros(B * N, self.num_bins, device=device)
        hist.scatter_add_(
            1, patches_flat, torch.ones_like(patches_flat, dtype=torch.float32),
        )

        entropy = self.lut[hist.long()].sum(dim=1).reshape(B, -1)
        entropy_softmax = F.softmax(entropy / self.temperature, dim=1)
        return entropy_softmax.reshape(B, H, W, 1)