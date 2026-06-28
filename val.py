import argparse
import csv
import os
import parser

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.nn import functional as F

from util import *

class Test:
    def __init__(self, batch_size, tf_weights, images_csv, asr_csv, target_attack) -> None:
        
        self.table_content_top1 = []
        self.table_content_top5 = []
           
        self.batch_size = batch_size
        self.images_csv = images_csv
        self.tf_weights = tf_weights
        self.asr_csv = asr_csv
        self.target_attack = target_attack
        
        self.target_models = [
            'resnet50',
            'vgg16_bn',
            # "resnet18",
            'inception_v3',
            'densenet121',
            'resnetv2_101x3_bitm',
            # 'vit_tiny_patch16_224',
            # 'deit_tiny_patch16_224'
            'vit_base_patch16_224',
            # 'vit_large_patch16_224',
            # 'vit_small_patch16_224',
            'deit_base_patch16_224',
            # 'deit3_base_patch16_224',
            'swin_base_patch4_window7_224',
            'pit_b_224',
            'levit_128s',
            'convit_base',
        ]
        
    def __call__(self, images_dir):

        assert images_dir is not None

        dirs = images_dir.split('/')
        file_name = dirs[-1]
        
        assert file_name != ''

        preprocess = transforms.Compose([
            transforms.ToTensor()
        ])

        entry = [file_name]

        for tgt_model_name in self.target_models:
            
            top1, top5 = 0, 0
            images_dataset = NIPS_GAME(images_dir, self.images_csv, preprocess)
            images_loader = torch.utils.data.DataLoader(images_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2, pin_memory=True)

            if  tgt_model_name in self.target_models[:4]:
                model = load_torch_net(tgt_model_name)
            else:
                model = load_vit(tgt_model_name)    

            for i, (x, name, y, target) in enumerate(images_loader):

                x = x.cuda()
                y = y.cuda()
                if self.target_attack:
                    y = target.cuda()

                if 'tf' in tgt_model_name:
                    logits = model(x)[0]
                else:
                    logits = model(x)
                pred_top1 = logits.topk(k=1, largest=True).indices
                pred_top5 = logits.topk(k=5, largest=True).indices
                                
                top1 += (pred_top1.squeeze(dim=1) == y).sum().item()
                top5 += (pred_top5 == y.unsqueeze(dim=1).expand(-1, 5)).sum().item()
            if self.target_attack:
                top1_acc = round((top1 / len(images_dataset))*100, 3) # taraget attack success rate
            else:
                top1_acc = round((1 - top1 / len(images_dataset))*100, 3) # untarget attack success rate
                
                
            entry.append(top1_acc)

            print(f'file: {file_name} | target_model:{tgt_model_name} | attack_suc:{top1_acc}')
        self.table_content_top1.append(entry)
        self.to_csv()
        
    def to_csv(self):

        cols = ['attack'] + self.target_models
        df = pd.DataFrame(self.table_content_top1, columns=cols)
        if os.path.exists(self.asr_csv):
            df.to_csv(self.asr_csv, mode='a', index=False, header=False)
        else:
            df.to_csv(self.asr_csv, mode='a', index=False)        
                
                
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='test attacks ASR')
    parser.add_argument('--batch_size', default=20, type=int, help='the batch size of test examples')
    parser.add_argument('--input_dir', required=True, type=str, help='directory of test examples')
    parser.add_argument('--images_csv', default='./dataset/dev_dataset.csv', type=str, help='datasets path of csv')
    parser.add_argument('--asr_csv', default='./results/csvs/tar.csv', type=str, help='write test ASR output in csv')
    parser.add_argument('--tf_weights', default='weight/to/path', type=str, help='the weights of tf models')
    parser.add_argument('--target_attack', default=False, action='store_true', help='')

    args = parser.parse_args()

    test = Test(args.batch_size, args.tf_weights, args.images_csv, args.asr_csv, args.target_attack)
    test(args.input_dir)