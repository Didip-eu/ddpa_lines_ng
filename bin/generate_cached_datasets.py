#!/usr/bin/env python3
"""
From a dataset of images, generate Tormented crops and save them as tensors, for later use in training.

Usage:

```
# generate training and validation sets, with 6 patches out of every source image
PYTHONPATH=. ./bin/ddp_generate_cached_datasets.py --img_paths dataset/*.img.jpg --repeat 6
# generate only validation set
PYTHONPATH=. ./bin/ddp_generate_cached_datasets.py --img_paths dataset/*.img.jpg --repeat 6 --subsets val
```

"""

import kornia.utils  # tormentor calls kornia.utils, which 'import kornia' does not load in kornia 0.8.3
import tormentor
import math
from pathlib import Path
import sys
import random
import hashlib

import torch
import matplotlib.pyplot as plt

import fargv
fargv.util.verbosity=1 # for --help to display option descriptions
from fargv import FargvChoice, FargvInt, FargvFloat, FargvPositional, FargvTuple

sys.path.append( str(Path(__file__).parents[1] ))

from libs import segviz, transforms as tsf
from libs import lineseg_datasets as lsgds
from libs.train_utils import split_set


p = {
        'img_paths': FargvPositional(default=list(Path("dataset").glob('*.img.jpg'))),
        'repeat': (1, "Number of patch samples to generate from one image."),
        'img_size': 1024,
        'subsets': ['train', 'val'],
        'log_tsv': True,
        'dummy': False,
        'img_suffix': '.img.jpg',
        'lbl_suffix': '.lines.gt.json',
        'device': FargvChoice(['cpu', 'cuda', 'cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'], description="Computing device"),
        'visual_check': (False, "Dry-run: no serialization + visual check of transformed samples."),
        'aug_style': (0, "Augmentation style"),
}


args, _ = fargv.parse( p )

random.seed(46)
imgs = list([ Path( ip ) for ip in args.img_paths ])
lbls = [ str(img_path).replace(args.img_suffix, args.lbl_suffix) for img_path in imgs ]

img_root_path = imgs[0].parent

imgs_train, imgs_test, lbls_train, lbls_test = split_set( imgs, lbls )
imgs_train, imgs_val, lbls_train, lbls_val = split_set( imgs_train, lbls_train )

if args.log_tsv:
    for subset, log_tsv_file in ((imgs_train, 'train_ds.tsv'), (imgs_val, 'val_ds.tsv'), (imgs_test, 'test_ds.tsv')):
        tsv_path = img_root_path.joinpath(log_tsv_file)
        with open( img_root_path.joinpath(log_tsv_file), 'w') as tsv:
            for path in subset:
                tsv.write('{}\t{}\n'.format(path.name, path.name.replace(args.img_suffix, args.lbl_suffix)))

# for training, Torment at will (normalization applied by encapsulating AugmentedDS class)
ds_train = lsgds.LineDetectionDataset( imgs_train, lbls_train, min_size=args.img_size, normalize=False)
aug = tsf.build_tormentor_augmentation_for_crop_training( crop_size=args.img_size, crop_before=False, style_idx=args.aug_style )
ds_aug = tormentor.AugmentedDs( ds_train, aug, computation_device=args.device, augment_sample_function=lsgds.LineDetectionDataset.augment_with_bboxes )


transform_hash = hashlib.md5( repr(aug).encode('utf-8')).hexdigest()
cache_path=img_root_path.joinpath(f'cached.{transform_hash}.{args.aug_style}')
print(f"Cache path: {cache_path}")
if args.dummy:
    sys.exit()

cache_path.mkdir( exist_ok=True )
with open( cache_path.joinpath('tormentor_parameters.txt'), 'w') as torm_if:
    torm_if.write( repr(aug) )

if args.visual_check:
    for i in range(10):
        fig, (ax0, ax1, ax2, ax3) = plt.subplots(ncols=4, figsize=(15, 4)) 
        ax0.imshow( ds_train[i][0].permute(1,2,0))
        ax1.imshow( torch.sum( ds_train[i][1]['masks'], axis=0) )
        tsf_sample = ds_aug[i]
        ax2.imshow( tsf_sample[0].permute(1,2,0))
        ax3.imshow( torch.sum( tsf_sample[1]['masks'], axis=0) )
        plt.show()

    sys.exit()



if 'train' in args.subsets:
    ds_train_cached = lsgds.CachedDataset( data_source = ds_aug )
    ds_train_cached.serialize( subdir=f'{cache_path}/train', repeat=args.repeat)

# for validation and test, only crops
ds_val = lsgds.LineDetectionDataset( imgs_val, lbls_val, min_size=args.img_size, normalize=False)
augCropCenter = tormentor.RandomCropTo.new_size( args.img_size, args.img_size )
augCropLeft = tormentor.RandomCropTo.new_size( args.img_size, args.img_size ).override_distributions( center_x=tormentor.Uniform((0, .6)))
augCropRight = tormentor.RandomCropTo.new_size( args.img_size, args.img_size ).override_distributions( center_x=tormentor.Uniform((.4, 1)))
aug = ( augCropCenter ^ augCropLeft ^ augCropRight ).override_distributions(choice=tormentor.Categorical(probs=(.33, .34, .33)))
ds_val = tormentor.AugmentedDs( ds_val, aug, computation_device=args.device, augment_sample_function=lsgds.LineDetectionDataset.augment_with_bboxes )

if 'val' in args.subsets:
    ds_val_cached = lsgds.CachedDataset( data_source = ds_val )
    ds_val_cached.serialize( subdir=f'{cache_path}/val', repeat=args.repeat)

ds_test = lsgds.LineDetectionDataset( imgs_test, lbls_test, min_size=args.img_size )
ds_test = tormentor.AugmentedDs( ds_test, aug, computation_device=args.device, augment_sample_function=lsgds.LineDetectionDataset.augment_with_bboxes )

if 'test' in args.subsets:
    ds_test_cached = lsgds.CachedDataset( data_source = ds_test )
    ds_test_cached.serialize( subdir=f'{cache_path}/test', repeat=4)

