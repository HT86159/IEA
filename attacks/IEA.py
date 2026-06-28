import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
from .attack import Attack
import os
from util import *


"""
    IEA with different input augmentation (DTMI)
"""
class IEA(Attack):
    def __init__(self, 
                 model, 
                 eps=16/255, 
                 alpha=2/255, 
                 steps=300, 
                 gamma=0.01,
                 mc_iters=10,
                 loss_type="ce",
                 target_attack=1,
                 resize_rate=1.15, # DI
                 diversity_prob=0.7,
                 kernel_name='gaussian', # TI
                 kernel_size=5,
                 sigma=3
                 ) -> None:
        super().__init__("IEA", model, loss_type=loss_type, target_attack=target_attack)
    
        self.eps = eps
        self.alpha = alpha
        self.steps = steps
        self.gamma = gamma
        self.mc_iters = mc_iters
        self.mc_noise = []

        # DIM
        self.resize_rate = resize_rate
        self.diversity_prob = diversity_prob

        # TIM
        self.kernel_name = kernel_name
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.stacked_kernel = torch.from_numpy(kernel_generation(kernel_size, sigma, kernel_name)).cuda()

        assert kernel_size == 5 and sigma == 3 and kernel_name == 'gaussian'


    def sample_model(self):
        self.mc_noise = []
        with torch.no_grad():
            for name, mp in self.model.named_parameters():
                sh = mp.shape
                if len(sh) > 1:
                    sh_mul = np.prod(sh[1:])
                    temp = mp.view(sh[0], -1).norm(dim=1, keepdim=True).repeat(1, int(sh_mul)).view(mp.shape)
                    temp = torch.normal(0, self.gamma * temp).to(mp.data.device)
                else:
                    temp = torch.empty_like(mp, device=mp.data.device)
                    temp.normal_(0, self.gamma * (mp.view(-1).norm().item() + 1e-16))
                self.mc_noise.append(temp)
                mp.data.add_(self.mc_noise[-1])
    
    def recover(self):
        self.mc_noise = iter(self.mc_noise)
        with torch.no_grad():
            for name, mp in self.model.named_parameters():
                mp.data.sub_(next(self.mc_noise))

    def forward(self, images, labels):

        images = images.clone().detach()
        labels = labels.clone().detach()
        advs = images.clone().detach().requires_grad_()

        # momentum gradients
        grads = torch.zeros_like(images, requires_grad=False)
                
        min_x = images - self.eps
        max_x = images + self.eps
        
        for i in range(self.steps):
            advs.requires_grad = True

            # integrated gradients
            ag_grad = 0
            epoch_loss = 0

            # inner calculation for increasing model smoothness
            for j in range(self.mc_iters):
                
                # DI
                DI_advs = input_diversity(advs)
                self.mc_noise = []

                # implicitly sample model
                self.sample_model()

                # get different loss value
                if self.loss_type.lower() == "logits":
                    loss = -self.get_logitsLoss_with_label(DI_advs, labels)
                elif self.loss_type.lower() == "ce":
                    loss = self.get_CELoss_with_label(DI_advs, labels)
                else:
                    raise NotImplementedError
                
                # if targeted attack
                if self.target_attack:
                    loss = -loss

                epoch_loss += loss.item()
                loss.backward()

                # calculate gradient of sampled model and accumulate
                ag_grad = ag_grad + advs.grad.data
                advs.grad.zero_()

                # recover from above sampled model
                self.recover()

            ag_grad /= self.mc_iters
            epoch_loss /= self.mc_iters
            print("Epoch: {} | Mean Loss: {:.6f}".format(i, epoch_loss))

            # TI
            grad = F.conv2d(ag_grad, self.stacked_kernel, bias=None, stride=1, padding=(2, 2), groups=3) 

            # MI
            noise = grads + grad / torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True)
            grads = noise

            advs = advs + self.alpha * torch.sign(noise)
            advs = torch.clamp(advs, min=0, max=1).detach()
            advs = torch.min(torch.max(advs, min_x), max_x).detach()
        
        return advs
            