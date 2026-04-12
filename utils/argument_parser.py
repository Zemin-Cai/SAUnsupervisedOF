import argparse
import json
import os
import torch

def get_arguments():
    parser = argparse.ArgumentParser()
    add = parser.add_argument

    add('--name', type=str, default='', help="name your experiment")
    add('--ckpt_dir', type=str, default='')
    add('--log_dir', type=str, default='')
    add('--restore_ckpt', type=str, default='')
    add('--init_step', type=int, default=0)
    add('--dataset_train', type=str, default='') #, choices=['Chairs', 'Sintel', 'KITTI', 'HD1K']
    add('--dataset_test', type=str, default='')  #, choices=['Chairs', 'Sintel', 'KITTI', 'HD1K']
    add('--data_in_grayscale', action='store_true', help='indicate inputs are in grayscale')
    add('--num_workers', type=int, default=4)
    add('--seed', type=int, default=1234)
    add('--debug', action='store_true', help='if True, no checkpoint file will be created')
    add('--sequentially', action='store_true', help='Apply photometric loss function in a sequential way to reduce memory cost')
    add('--VAL_FREQ', type=int, default=1000, help='validation frequency')
    add('--LOG_FREQ', type=int, default=100, help='log frequency')

    add('--batch_size', type=int, default=1)
    add('--num_steps', type=int, default=0)

    #Evaluation
    add('--eval', type=str, nargs='+', choices=['flow', 'match'], default='flow')
    add('--eval_on_train', action='store_true', help='Evaluate on train set')

    #Optimization
    add('--optimizer', type=str, choices=['adam', 'adamw', 'sgd'], default='adam')
    add('--lr', type=float, default=0.0002)
    add('--lr_decay_max', type=float, default=0.001)
    add('--scheduler', type=str, choices=['smurf', 'raft'], default='smurf')
    add('--end_warmup_step', type=int, default=0)
    add('--lr_decay_step', type=int, default=0)
    add('--wdecay', type=float, default=.00005)
    add('--epsilon', type=float, default=1e-8)
    add('--clip', type=float, default=1.0)
    add('--mixed_precision', action='store_true', help='use mixed precision')
    add('--sequence_weight', type=float, default=0.8)

    #Model
    add('--mode', type=str, choices=['flow_only', 'flow_affine'], default='flow_only')
    add('--model', type=str, choices=['raft', 'gma', 'scv','searaft'], default='raft')
    add('--raft_mode', type=str, choices=['small', 'basic', 'sea'], default='sea', help='RAFT model variant: small (lightweight), basic (original), sea (SEA-RAFT)')
    add('--iters', type=int, default=6)
    add('--dim_out_flow', type=int, default=2)
    add('--dropout', type=float, default=0.0)
    add('--crop_size', type=int, nargs='+', default=None)
    add('--occlusions', type=str, choices=['wang', 'brox', 'none'], default='wang')
    add('--pad_mode', type=str, choices=['zeros', 'replicate', 'reflect'], default='zeros')
    add('--upsampling_mode', type=str, choices=['bilinear', 'bicubic', 'convex'], help='flow upsampling', default='convex')
    add('--num_blocks', type=int, default=2)
    add('--convnext_kernel_size', type=int, default=7, choices=[3, 5, 7, 9], help='Kernel size for ConvNeXt block depthwise convolution')
    add('--convnext_version', type=str, default='v2', choices=['v1', 'v2'], help='Version of ConvNeXt block to use: v1 (GELU) or v2 (PReLU with GRN)')

    #Augmentations
    add('--random_eraser', default = True, help='Use random eraser eraser')

    #Photometric loss
    add('--photometric_loss_type', type=str, default='original', choices=['original', 'tac'], help='Type of photometric loss to use: original or TAC (TAC combines Chabonnier and Census loss)')
    add('--census_weight_flow', type=float, default=1.0)
    add('--unflow_weight_flow', type=float, default=0.0)
    add('--l1_weight_flow', type=float, default=0.0)
    add('--tac_weight_flow', type=float, default=1.0, help='Weight for TAC loss (combines Chabonnier and Census loss)')
    add('--census_patch_size', type=int, default=7)
    add('--use_full_size_warping', default=True)

    #Smoothness loss
    add('--smoothness_order', type=int, choices=[1, 2], help='Order of the gradient of the flow used in the smoothness loss',default=1)
    add('--smoothness_weight', type=float, default=2.5)

    #Selfsup loss
    add('--selfsup_starting_step', type=int, default=0)
    add('--selfsup_end_rising_step', type=int, default=0)
    add('--selfsup_weight_max', type=float, default=0.3)
    add('--selfsup_distance', type=str, choices=['l1', 'charbonnier', 'huber', 'huber_charbonnier'], default='charbonnier', help='Distance used to compare the flow from the teacher and the flow from the student')

    # GMA args
    add('--position_only', default=False, action='store_true', help='only use position-wise attention')
    add('--position_and_content', default=False, action='store_true', help='use position and content-wise attention')
    add('--num_heads', default=1, type=int, help='number of heads in attention and aggregation')

    # SCV args
    add('--upsample-learn', action='store_true', default=False, help='If True, use learned upsampling, otherwise, use bilinear upsampling.')
    add('--gamma', type=float, default=0.8, help='exponential weighting')
    add('--num_k', type=int, default=32, help='number of hypotheses to compute for knn Faiss')
    add('--max_search_range', type=int, default=100, help='maximum search range for hypotheses in quarter resolution')
                        
    args = parser.parse_args()
    args.num_gpus = max(1, torch.cuda.device_count())
    args.batch_size //= args.num_gpus

    args.upsampling_mode = 'bilinear' if args.raft_mode == 'small' else args.upsampling_mode

    set_photometric_loss_weights(args)

    if args.crop_size is None:
        if 'kitti' in args.dataset_train.lower():
            args.crop_size = [296, 696]
        elif 'chairs' in args.dataset_train.lower():
            args.crop_size = [368, 496]
        elif 'sintel' in args.dataset_train.lower():
            args.crop_size = [368, 496]
        else:
            raise NotImplementedError

    if args.occlusions is None:
        if 'kitti' in args.dataset_train.lower():
            args.occlusions = 'brox'
        elif 'chairs' in args.dataset_train.lower():
            args.occlusions = 'wang'
        elif 'sintel' in args.dataset_train.lower():
            args.occlusions = 'wang'
        else:
            raise NotImplementedError

    if args.smoothness_weight is None:
        if 'kitti' in args.dataset_train.lower():
            args.smoothness_weight = 4.
        elif 'chairs' in args.dataset_train.lower():
            args.smoothness_weight = 4.
        elif 'sintel' in args.dataset_train.lower():
            args.smoothness_weight = 2.5
        else:
            raise NotImplementedError

    if args.smoothness_order is None:
        if 'kitti' in args.dataset_train.lower():
            args.smoothness_order = 2
        elif 'chairs' in args.dataset_train.lower():
            args.smoothness_order = 1
        elif 'sintel' in args.dataset_train.lower():
            args.smoothness_order = 1
        else:
            raise NotImplementedError

    return args

def assert_photometric_loss(args):
    if args.photometric_loss_type == 'tac':
        # For TAC loss, only tac_weight_flow should be used, others should be zero
        return args.census_weight_flow == 0. and args.unflow_weight_flow == 0. and args.l1_weight_flow == 0.
    else:
        # For original loss, preserve the original logic: only check that you don't have both unflow and l1
        return not (args.unflow_weight_flow > 0. and args.l1_weight_flow > 0.)

def set_photometric_loss_weights(args):
    if args.photometric_loss_type == 'tac':
        # For TAC loss, automatically set all original loss weights to 0.0
        args.census_weight_flow = 0.0
        args.unflow_weight_flow = 0.0
        args.l1_weight_flow = 0.0
        
        # TAC loss combines Chabonnier and Census loss with fixed weights
        # Chabonnier loss will use the logic from photometric_loss_utils.py with masks
        args.chabonnier_weight_flow = 0.85 * args.tac_weight_flow
        args.census_weight_flow_tac = 0.15 * args.tac_weight_flow
        args.ssim_weight_flow = 0.
    else:
        # For original loss, verify and set weights
        assert not (args.unflow_weight_flow > 0. and args.l1_weight_flow > 0.), 'You have to choose between L1 and Census or Unflow loss'
        
        if args.unflow_weight_flow > 0.:
            args.ssim_weight_flow = 0.85 * args.unflow_weight_flow
            args.l1_weight_flow = 0.15 * args.unflow_weight_flow
        else:
            args.ssim_weight_flow = 0.
        
        if hasattr(args, 'unflow_weight_flow'):
            del args.unflow_weight_flow


def save_args(args, dir):
        with open(os.path.join(dir, 'config.json'), 'w') as f:
            json.dump(args.__dict__, f, indent=2)