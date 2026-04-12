import numpy as np
import random
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

import cv2
cv2.setNumThreads(0)
cv2.ocl.setUseOpenCL(False)

from .augmentations import BasicAugmentor

class AugmentorAffine(BasicAugmentor):
    def __init__(self, args):
        super(AugmentorAffine, self).__init__(args)

    def generate_meshgrid_and_apply(self, img1, bounds=[50, 100]):
        ht, wd = img1.shape[:2]
        mean_color = np.mean(img1.reshape(-1, 3), axis=0)
        points_list = []
        colors_list = []

        for _ in range(1):
            # Randomly select a rectangle
            x0 = np.random.randint(0, wd)
            y0 = np.random.randint(0, ht)
            dx = np.random.randint(bounds[0], bounds[1])
            dy = np.random.randint(bounds[0], bounds[1])

            # Ensure the rectangle stays within image bounds
            x1 = min(x0 + dx, wd)
            y1 = min(y0 + dy, ht)

            # Generate a meshgrid for the rectangle
            x_coords = np.arange(x0, x1)
            y_coords = np.arange(y0, y1)
            xx, yy = np.meshgrid(x_coords, y_coords)

            # Flatten the meshgrid to get a list of (x, y) points
            meshgrid_points = list(zip(xx.ravel(), yy.ravel()))
            meshgrid_points = torch.tensor(meshgrid_points, dtype=torch.float32)
            points_list.append(meshgrid_points)

            # Add a random bias to the mean color
            color_bias = np.random.uniform(-30, 30, size=3)  # Bias in the range [-30, 30]
            biased_color = np.clip(mean_color + color_bias, 0, 255)  # Ensure valid RGB values
            colors_list.append(biased_color)

            # Apply the biased color to the selected region
            img1[y0:y1, x0:x1, :] = biased_color

        return img1, points_list, colors_list


    def generate_random_affine_transform(self, scale_range=(0.9, 1.1), rotation_range=(-5, 5), translation_range=(-1, 1)):
        """
        Generate a random affine transformation matrix.

        Parameters:
            scale_range: Tuple (min_scale, max_scale), range for random scaling.
            rotation_range: Tuple (min_angle, max_angle), range for random rotation in degrees.
            translation_range: Tuple (min_translation, max_translation), range for random translations (in pixels).

        Returns:
            affine_matrix: A 2x3 affine transformation matrix.
        """
        # Random scaling
        scale = np.random.uniform(*scale_range)

        # Random rotation in degrees
        angle = np.random.uniform(*rotation_range)
        radians = np.deg2rad(angle)

        # Random translation
        tx = np.random.uniform(*translation_range)
        ty = np.random.uniform(*translation_range)

        # Construct the affine transformation matrix
        rotation_matrix = np.array([
            [np.cos(radians), -np.sin(radians)],
            [np.sin(radians), np.cos(radians)]
        ]) * scale

        affine_matrix = np.hstack((rotation_matrix, np.array([[tx], [ty]])))
        affine_matrix = torch.tensor(affine_matrix, dtype=torch.float32)

        return affine_matrix


    def affine_transform(self, points_list, matrix):
        all_transformed_points = []
        for points in points_list:
            points = points.clone().detach().float()
            ones = torch.ones(points.size(0), 1)
            points = torch.cat([points, ones], dim=1)
            transformed_points = torch.matmul(points, matrix.T)
            all_transformed_points.append(transformed_points)
        return all_transformed_points


    def assign_values_to_image_pytorch(self, image, points_list, values_list):
        points_list = [torch.round(points).long() for points in points_list]
        # Ensure the points are within image bounds
        h, w = image.shape[:2]
        for points, value in zip(points_list, values_list):
            mask = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
            points = points[mask]
            # Assign the value to the corresponding pixel positions
            for point in points:
                x, y = point
                image[y, x] = value  # Modify the image tensor
        return image


    def make_mask(self, mask_eraser, points_list):
        points_list = [torch.round(points).long() for points in points_list]
        # Ensure the points are within image bounds
        h, w = mask_eraser.shape[:2]
        for points in points_list:
            mask = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
            points = points[mask]
            # Assign the value to the corresponding pixel positions
            for point in points:
                x, y = point
                mask_eraser[y, x] = 0  # Modify the image tensor
        return mask_eraser


    def compute_warp(self, points_list, transpoints_list):
        warp_list = []

        # 使用 zip() 来配对 points_list 和 transpoints_list 中的每一对点
        for points, transpoints in zip(points_list, transpoints_list):
            # 计算 warp（变换）并添加到列表中
            warp = transpoints-points
            warp_list.append(warp)

        return warp_list

    def contact_points_warp(self, points_list, warp_list):
        warping_list = []
        for points, warp in zip(points_list, warp_list):
            warping = torch.concat([points, warp], dim=1)
            warping_list.append(np.array(warping))
        points_list.clear()
        warp_list.clear()
        target_length = 10000
        padded_warping_list = np.full((3, target_length, 4), 999, dtype=np.float32)
        for i, item in enumerate(warping_list):
            padded_warping_list[i, :item.shape[0], :] = item
        return np.array(padded_warping_list)


    def __call__(self, img1, img2):
        example = {}

        if self.args.use_full_size_warping:
            img1, img2, uncropped_img1, uncropped_img2, pad_params, orig_dims = self.spatial_transform(img1, img2)

            example.update({
                'ims_uncropped': np.stack([np.ascontiguousarray(uncropped_img1), np.ascontiguousarray(uncropped_img2)]),
                'pad_params': pad_params,
                'orig_dims': orig_dims,
            })

        else:
            img1, img2 = self.spatial_transform(img1, img2)

        if self.args.no_photo_aug:
            img1_aug, img2_aug = img1, img2
            ht, wd = img1_aug.shape[:2]
            mask_eraser1 = np.ones((ht, wd, 1))
            mask_eraser2 = np.ones_like(mask_eraser1)
        else:
            img1_aug, img2_aug = self.global_color_transform(img1, img2)
            ht, wd = img1_aug.shape[:2]
            mask_eraser1 = np.ones((ht, wd, 1))
            mask_eraser2 = np.ones_like(mask_eraser1)

            img1_affine, points_list, colors_list =  self.generate_meshgrid_and_apply(img1)
            matrix = self.generate_random_affine_transform()
            transpoints_list=self.affine_transform(points_list, matrix)
            warp_list = self.compute_warp(points_list, transpoints_list)
            img2_affine = self.assign_values_to_image_pytorch(img2, transpoints_list, colors_list)
            warping_list = self.contact_points_warp(points_list, warp_list)
            img1_affine_aug, img2_affine_aug = self.global_color_transform(img1_affine, img2_affine)
            img1_aug_stud = self.selfsup_transform(img1_affine_aug)
            img2_aug_stud = self.selfsup_transform(img1_affine_aug)
            mask_eraser1_stud = self.selfsup_transform(mask_eraser1)
            mask_eraser2_stud = self.selfsup_transform(mask_eraser2)
            valid = np.ones((1, 1, *self.crop_size))

        example.update({
            'ims': np.stack([np.ascontiguousarray(img1), np.ascontiguousarray(img2)]),
            'ims_aug': np.stack([np.ascontiguousarray(img1_aug), np.ascontiguousarray(img2_aug)]),
            'ims_affine': np.stack([np.ascontiguousarray(img1_affine), np.ascontiguousarray(img2_affine)]),
            'ims_aug_stud': np.stack([np.ascontiguousarray(img1_aug_stud), np.ascontiguousarray(img2_aug_stud)]),
            'masks_eraser': np.stack([np.ascontiguousarray(mask_eraser1), np.ascontiguousarray(mask_eraser2)]),
            'masks_eraser_stud': np.stack([np.ascontiguousarray(mask_eraser1_stud), np.ascontiguousarray(mask_eraser2_stud)]),
            'valid': np.ascontiguousarray(valid),
            'warping_list':np.ascontiguousarray(warping_list),
        })

        return example


