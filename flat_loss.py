import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import pyplot
from util import *
import torchvision.transforms as T
from tqdm import tqdm
import argparse
import shutil

def plot_loss_surface():
    plt.style.use('seaborn-whitegrid')
    shutil.rmtree(matplotlib.get_cachedir())
    # palette = pyplot.get_cmap('Set1')
    # font1 = {
    #     'family' : 'Times New Roman',
    #     'weight' : 'normal',
    #     'size'   : 18,
    # }


    attack_names = [
        "Clean", "SU", "AdaEA", "IAA", "IEA"
    ]

    model_names = [
        "resnet50",
        "inception_v3",
        "vgg16_bn",
        "vit_base_patch16_224",
        "deit_base_patch16_224"
    ]

    model_s = [
        'ResNet50',
        'Inc-v3',
        'VGG16',
        'ViT-B',
        'DeiT-B'
    ]

    num_figs = len(model_names)


    data_paths = [f"./results/loss/to_{model_name}.npy" for model_name in model_names]
    plot_path = "/path/to/loss_surface.png"


    iters=list(range(-20, 21, 1))

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams['font.size'] = 16 


    fig, axs = plt.subplots(nrows=1, ncols=len(model_names), figsize=(20, 6))

    for i, model in zip(range(num_figs), model_names):
        s = model_s[i]
        res = np.load(data_paths[i], allow_pickle=True).item()
        
        ax = axs[i] 
        for j, attack in enumerate(attack_names):

            mydata = res[model][attack] / 1000
            avg=np.mean(mydata, axis=0)
            std=np.std(mydata, axis=0)
            r1 = list(map(lambda x: x[0]-x[1], zip(avg, std))) 
            r2 = list(map(lambda x: x[0]+x[1], zip(avg, std)))
            ax.plot(iters, avg, label=attack, linewidth=1)
            ax.fill_between(iters, r1, r2, alpha=0.9)
            
            ax.set_title(s, fontsize=16)
            ax.set_xlabel(r'$\alpha$')
            ax.set_ylabel(r'Loss')
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.1f'))


    lines, labels = axs[2].get_legend_handles_labels()

    fig.legend(lines, labels, loc='outside upper center', ncol=5, frameon=True)

    plt.subplots_adjust(top=0.85)
    plt.subplots_adjust(wspace = 0.4)

    plt.savefig(plot_path.replace("png","pdf"), format='pdf')
    plt.savefig(plot_path, format='png')


def get_flat_loss():

    b = 50
    ce = nn.CrossEntropyLoss(reduction='sum')

    # already generated adversarial examples by different baselines
    input_dirs = [
        "/clean/datasets/path",
        "/adv/SU_DTMI/path",
        "/adv/AdaEA_DTMI/path",
        "/adv/IAA_DTMI/path",
        "/adv/IEA/path"
    ]
    
    attack_names = [
        "Clean", "SU", "AdaEA", "IAA", "IEA"
    ]

    eval_model_names = [
        "resnet50",
        "inception_v3",
        "vgg16_bn",
        "densenet121",
        "vit_base_patch16_224",
        "deit_base_patch16_224"
    ]

    data_loaders = []
    
    trans = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor()
    ])
    for input_dir in input_dirs:
        dataset = NIPS_GAME(dir=input_dir, 
                                csv_path="./dataset/dev_dataset.csv", 
                                transform=trans)
        
        loader = torch.utils.data.DataLoader(dataset, 
                                                batch_size=b, 
                                                shuffle=False, 
                                                num_workers=0, 
                                                pin_memory=True)

        data_loaders.append(loader)
    

    eval_models = []
    for name in eval_model_names:
        if "224" in name:
            eval_models.append(load_vit(name))
        else:
            print(name)
            eval_models.append(load_torch_net(name))
    
    norm_ds = []
    num_ds = 10
    for i in range(num_ds):

        temp_d = np.random.normal(0, 1, size=(1, 3, 224, 224))
        t = temp_d.reshape(1, -1)
        t_norm = t / np.linalg.norm(t, axis=1, ord=2)[:, None]
        t_norm = t_norm.reshape(1, 3, 224, 224)
        norm_ds.append(t_norm)

    res = {}
    for model_name, model in zip(eval_model_names, eval_models):
        res[model_name] = {}
        
        for attack, loader in zip(attack_names, data_loaders):
            
            alpha_list = np.arange(-20, 21, 1)
            loss_res = np.zeros((num_ds, alpha_list.shape[0]))
            for i, norm_d in enumerate(norm_ds):

                for j, alpha in tqdm(enumerate(alpha_list)):

                    for _, (x, name, y, target) in enumerate(loader):
                        x = x + alpha * norm_d
                        x = torch.clamp(x.float(), min=0, max=1).cuda()
                        tar = target.cuda()
                        logits = model(x)
                        loss = ce(logits, tar)
                        print(f'loss: {loss.item()}')
                        loss_res[i][j] += loss.item()     
            res[model_name][attack] = loss_res
        np.save(f"./results/loss/to_{model_name}.npy", res)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='flatness loss surface in PyTorch')

    parser.add_argument('--model_name', default='./dataset/dev_dataset.csv', type=str, help='csv info of clean examples')
    parser.add_argument('--save_path', default='/clean/datasets/path', type=str, help='directory of clean examples')

    args = parser.parse_args()
    get_flat_loss()
    plot_loss_surface()