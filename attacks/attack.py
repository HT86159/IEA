import torch
import torch.nn as nn
from torchvision import transforms


class Attack:
    def __init__(self, name, model, loss_type, target_attack) -> None:
        
        """
            name: attack name
            model: model to attack
        """
        self.name = name
        self.model = model
        
        self.CE_criterion = nn.CrossEntropyLoss(reduction='sum')

        assert isinstance(loss_type, str) and isinstance(target_attack, int)
        
        self.loss_type = loss_type
        self.target_attack = target_attack

    
    def get_logitsLoss_with_label(self, x, y) -> torch.Tensor:
        """
            non-targeted attack logits loss
            x: (batch, 3, h, w)
            y: (batch(class id))
        """
        logits = self.model(x) # (batch, 1000)
        loss = logits.gather(1, y.unsqueeze(1)).squeeze(1).sum()
        return loss

    def get_CELoss_with_label(self, x, y) -> torch.Tensor:
        """
            non-targeted attack CE loss
            x: (batch, 3, h, w)
            y: (batch(class id)) 
        """
        logits = self.model(x)
        loss = self.CE_criterion(logits, y)
        return loss

    def forward(self, *input):
        
        raise NotImplementedError
    
    def __call__(self, *input):
        
        advs = self.forward(*input)
        
        return advs
    
if __name__ == '__main__':
    x = torch.randn((10,3,20,20))
    norm = torch.norm(x, p=2, dim=(1,2,3), keepdim=True)
    print(x.shape)
    print(norm.shape)