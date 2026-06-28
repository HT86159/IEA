import csv
import os
import random

import numpy as np
import pandas as pd
import scipy.stats as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torch.nn import functional as F
from torch.utils import data

from torch_nets import (tf_adv_inception_v3, tf_ens3_adv_inc_v3,
                        tf_ens4_adv_inc_v3, tf_ens_adv_inc_res_v2,
                        tf_inc_res_v2, tf_inception_v3, tf_inception_v4,
                        tf_resnet_v2_50, tf_resnet_v2_101, tf_resnet_v2_152)
import timm  

class NIPS_GAME(data.Dataset):
    def __init__(self, dir, csv_path, transform=None, use_tf=False):
        self.dir = dir   
        self.csv = pd.read_csv(csv_path, engine='python')
        self.transform = transform
        self.use_tf = use_tf
        
    def __getitem__(self, index):
        img_obj = self.csv.loc[index]
        ImageID = img_obj['ImageId'] + ".png"
        if self.use_tf:
            # match tf label style
            Truelabel = img_obj['TrueLabel']
            TargetClass = img_obj['TargetClass']
        else:      
            # match torch label style
            Truelabel = img_obj['TrueLabel'] - 1 
            TargetClass = img_obj['TargetClass'] - 1
        img_path = os.path.join(self.dir, ImageID)
        
        pil_img = Image.open(img_path).convert('RGB')

        if self.transform:
            data = self.transform(pil_img)
        else:
            data = pil_img
        return data, ImageID, Truelabel, TargetClass

    def __len__(self):
        return len(self.csv)                

class Normalize(nn.Module):

    def __init__(self, mean=0, std=1, mode='tensorflow'):
        """
        mode:
            'tensorflow':convert data from [0,1] to [-1,1]
            'torch':(input - mean) / std  mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        """
        super(Normalize, self).__init__()
        self.mean = mean
        self.std = std
        self.mode = mode

    def forward(self, input):
        size = input.size()
        x = input.clone()

        if self.mode == 'tensorflow':
            # x = x * 2.0 - 1.0  # convert data from [0,1] to [-1,1]
            x = (x - 0.5) * 2  # convert data from [0,1] to [-1,1]
        elif self.mode == 'torch':
            for i in range(size[1]):
                x[:, i] = (x[:, i] - self.mean[i]) / self.std[i]
        return x
 
def load_torch_net(model_name):
            
    source_models_name = [
        'resnet50',
        'resnet101',
        'resnet152',
        'inception_v3',
        'vgg16_bn',
        'vgg19_bn',
        'densenet121',
    ]
    assert model_name in source_models_name
    model = nn.Sequential(
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        getattr(models, model_name)(pretrained=True).eval()
    ).cuda()
    
    return model

def load_tf_net(net_name, model_dir, rap=False):
    """Load converted model"""
    model_path = os.path.join(model_dir, net_name + '.npy')

    if net_name == 'tf_inception_v3':
        net = tf_inception_v3
    elif net_name == 'tf_inception_v4':
        net = tf_inception_v4
    elif net_name == 'tf_resnet_v2_50':
        net = tf_resnet_v2_50
    elif net_name == 'tf_resnet_v2_101':
        net = tf_resnet_v2_101
    elif net_name == 'tf_resnet_v2_152':
        net = tf_resnet_v2_152
    elif net_name == 'tf_inc_res_v2':
        net = tf_inc_res_v2
    elif net_name == 'tf_adv_inception_v3':
        net = tf_adv_inception_v3
    elif net_name == 'tf_ens3_adv_inc_v3':
        net = tf_ens3_adv_inc_v3
    elif net_name == 'tf_ens4_adv_inc_v3':
        net = tf_ens4_adv_inc_v3
    elif net_name == 'tf_ens_adv_inc_res_v2':
        net = tf_ens_adv_inc_res_v2
    else:
        print('Wrong tf model name!')
        raise NotImplementedError

    model = nn.Sequential(
        # Images for inception classifier are normalized to be in [-1, 1] interval.
        Normalize('tensorflow'), 
        net.KitModel(model_path).eval().cuda())
    return model    

def load_vit(model_name):

    assert model_name in ['vit_base_patch16_224', 'vit_large_patch16_224', 'vit_small_patch16_224', 'deit_base_patch16_224', 'deit3_base_patch16_224', 'resnetv2_101x3_bitm']

    model = nn.Sequential(
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        timm.create_model(model_name, pretrained=True, num_classes=1000).eval()
    ).cuda()
    
    return model


def imgpath2tensor(img_path):
    """
        input:
            img_path: path to image
        return:
            tensor with shape: (1, 3, h, w) (val: 0~1)
    """
    to_tensor = transforms.ToTensor()
    return to_tensor(Image.open(img_path).convert("RGB")).unsqueeze(0)

def save_img(save_path, img, split_channel=False):
    """
        input: 
            img (0~1) with shape (h, w, 3)
        return:
            None
    """
    img_ = np.array(img * 255).astype('uint8')
    if split_channel:
        for i in range(img_.shape[2]):
            ch_path = save_path + "@channel{}.jpg".format(i)
            ch = Image.fromarray(img_[:, :, i])
            ch.save(ch_path)
    else:
        Image.fromarray(img_).save(save_path)

def kernel_generation(kernel_size, sigma, kernel_name="gaussian"):
    
    if kernel_name == 'gaussian':
        kernel = gkern(kernel_size, sigma).astype(np.float32)
    elif kernel_name == 'linear':
        kernel = lkern(kernel_size, sigma).astype(np.float32)
    elif kernel_name == 'uniform':
        kernel = ukern(kernel_size, sigma).astype(np.float32)
    else:
        raise NotImplementedError

    stack_kernel = np.stack([kernel, kernel, kernel])
    stack_kernel = np.expand_dims(stack_kernel, 1)
    return stack_kernel

def gkern(kernlen=5, nsig=3):
    """Returns a 2D Gaussian kernel array."""
    x = np.linspace(-nsig, nsig, kernlen)
    kern1d = st.norm.pdf(x)
    kernel_raw = np.outer(kern1d, kern1d)
    kernel = kernel_raw / kernel_raw.sum()
    return kernel

def ukern(kernlen=15):
    kernel = np.ones((kernlen,kernlen))* 1.0 /(kernlen*kernlen)
    return kernel

def lkern(kernlen=15):
    kern1d = 1-np.abs(np.linspace((-kernlen+1)/2, (kernlen-1)/2, kernlen)/(kernlen+1)*2)
    kernel_raw = np.outer(kern1d, kern1d)
    kernel = kernel_raw / kernel_raw.sum()
    return kernel

def scale_transform(input_tensor, m=5):
    outs = [(input_tensor) / (2**i) for i in range(m)]
    x_batch = torch.cat(outs, dim=0)
    return x_batch

def admix_transform(inputs, admix_images):
    inputs = torch.cat([inputs + 0.2 * admix_images[torch.randperm(admix_images.size(0))[0]].unsqueeze(dim=0) for i in range(3)], dim=0)
    inputs = torch.cat([inputs/(2**i) for i in range(5)], dim=0)
    return inputs

def input_diversity(x):
    resize_rate = 0.9
    diversity_prob = 0.5
    img_size = x.shape[-1]
    img_resize = int(img_size * resize_rate)

    if resize_rate < 1:
        img_size = img_resize
        img_resize = x.shape[-1]

    rnd = torch.randint(low=img_size, high=img_resize, size=(1,), dtype=torch.int32)
    rescaled = F.interpolate(x, size=[rnd, rnd], mode='bilinear', align_corners=False)
    h_rem = img_resize - rnd
    w_rem = img_resize - rnd
    pad_top = torch.randint(low=0, high=h_rem.item(), size=(1,), dtype=torch.int32)
    pad_bottom = h_rem - pad_top
    pad_left = torch.randint(low=0, high=w_rem.item(), size=(1,), dtype=torch.int32)
    pad_right = w_rem - pad_left

    padded = F.pad(rescaled, [pad_left.item(), pad_right.item(), pad_top.item(), pad_bottom.item()], value=0)

    return padded if torch.rand(1) < diversity_prob else x

if __name__ == "__main__":
    pass