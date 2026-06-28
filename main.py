import argparse
import csv
import os
import time

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn.functional as F

import attacks
from util import *


parser = argparse.ArgumentParser(description='attacks in PyTorch')

parser.add_argument('--input_csv', default='./dataset/dev_dataset.csv', type=str, help='csv info of clean examples')
parser.add_argument('--input_dir', default='/data/public/data/nipsgame2017_dataset/nipsgame2017_dataset', type=str, help='directory of clean examples')
parser.add_argument('--output_dir', default='./results', type=str, help='directory of crafted adversarial examples')

parser.add_argument('--model_dir', default='./torch_nets/model_weights/', type=str)
parser.add_argument('--attack_name', default='IEA', type=str, help='attacks name')
parser.add_argument('--model_name', default='resnet50', type=str, help='directory for test')
parser.add_argument('--use_tf', default=False, action='store_true', help='use tf models or not')

parser.add_argument('--target_attack', type=int, default=1, help='')
parser.add_argument('--loss_type', type=str, default="CE", help='')

parser.add_argument('--batch_size', type=int, default=10, help='mini-batch size (default: 1)')
parser.add_argument('--max_epsilon', default=16.0, type=float, help='max magnitude of adversarial perturbations')
parser.add_argument('--alpha', default=2.0, type=float, help='steps size')
parser.add_argument('--steps', default=300, type=int, help='max iteration')

parser.add_argument('--device', default='1', type=str, help='gpu device')
parser.add_argument('--use_gpu', default=True, type=bool, help='use gpu or not')
parser.add_argument('--batch_process', default=False, action='store_true')
parser.add_argument('--workers', default=0, type=int, help='number of data loading workers (default: 0)')

parser.add_argument('--gamma', default=0.01, type=float, help='hyper-perameters of IEA')
parser.add_argument('--mciters', default=10, type=int, help='hyper-perameters of IEA')


args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.device


def attack(): 

    model_name = args.model_name
    os.makedirs(args.output_dir, exist_ok=True)

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    clean_dataset = NIPS_GAME(args.input_dir, 
                            args.input_csv, 
                            preprocess, 
                            use_tf=args.use_tf
                            )
    clean_loader = torch.utils.data.DataLoader(clean_dataset, 
                                            batch_size=args.batch_size, 
                                            shuffle=False, 
                                            num_workers=args.workers, 
                                            pin_memory=True)

    if "224" in model_name: # ViT models
        model = load_vit(model_name)
    else:
        model = load_torch_net(model_name)

    atk = eval(f"attacks.{args.attack_name.upper()}(model, \
                    gamma=args.gamma, \
                    mc_iters=args.mciters, \
                    steps=args.steps, \
                    loss_type=args.loss_type,  \
                    target_attack=args.target_attack \
                )"
            )    

    for i, (x, name, y, target) in enumerate(clean_loader):

        x = x.cuda()
        target = y.cuda()

        if args.target_attack == 1:
            target = target.cuda()

        advs = atk(x, target)

        for k in range(advs.shape[0]):
            save_img(os.path.join(args.output_dir, name[k]), advs[k].detach().permute(1, 2, 0).cpu())
            print('attack in process, i = %d' % (k + 1))

    print('attack finished')
    with open('time_log.log', 'a') as f:
        f.write('{}, {}\n'.format(time.ctime(), args.output_dir))

if __name__ == '__main__':
    attack()

    