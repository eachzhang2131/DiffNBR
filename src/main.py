import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
import numpy as np
import argparse
from trainer import training
from data_loader import dataLoader
torch.autograd.set_detect_anomaly(True)


def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--dataset', type=str, default='Dunnhumby') # TaFeng  ValuedShopper RetailRocket
    parser.add_argument('--data_aug', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--dim', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--l2', type=float, default=0.0001)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=10) # early stopping metric: ndcg@10
    parser.add_argument('--evalEpoch', type=int, default=1)
    parser.add_argument('--isPretrain', type=int, default=0)
    parser.add_argument('--opt', type=str, default='Adam')
    parser.add_argument('--isTrain', type=int, default=1)
    parser.add_argument('--isTensorboard', type=int, default=0)
    parser.add_argument('--decay', type=float, default=0.4)
    # parser.add_argument('--ctx', type=int, default=3)
    parser.add_argument('--ce_m', type=float, default=1.0)  # useless
    parser.add_argument('--ce_n', type=float, default=1.0)  # useless
    # parser.add_argument('--asp', type=int, default=11)
    parser.add_argument('--testOrder', type=int, default=1)
    
    parser.add_argument('--loss_ce_weight', type=float, default=1.0)
    parser.add_argument('--loss_cl_weight', type=float, default=1.0) 
    parser.add_argument('--loss_diff_item_weight', type=float, default=1.0)
    parser.add_argument('--loss_diff_basket_weight', type=float, default=1.0)
    parser.add_argument('--loss_HSIC_weight', type=float, default=10000.0)
    parser.add_argument('--min_items_per_basket', type=float, default=1)
    parser.add_argument('--min_baskets_per_user', type=float, default=4)

    
    # diffusion model of basket-level args:
    parser.add_argument('--num_heads', type=int, default=8) 
    parser.add_argument('--schedule_sampler_name', type=str, default='lossaware') # 'uniform', 'lossaware', 'fixstep'
    parser.add_argument('--num_timesteps', type=int, default=20) # 20
    parser.add_argument('--diffusion_steps_basket', type=int, default=128, help='Diffusion step for basket') 
    parser.add_argument('--noise_schedule_basket', default='trunc_lin', help='Beta generation')  ## cosine, linear, trunc_cos, trunc_lin, pw_lin, sqrt
    parser.add_argument('--lambda_uncertainty', type=float, default=0.001, help='uncertainty weight') # lambda
    parser.add_argument('--dropout_diff', type=float, default=0, help='Dropout of diff transformer')
    parser.add_argument('--dropout_item', type=float, default=0.3, help='Dropout of item rep/CE/target')
    parser.add_argument('--dropout_basket', type=float, default=0, help='Dropout of basket rep/CE/target')

    parser.add_argument('--num_blocks', type=int, default=8, help='Number of Transformer blocks')
    parser.add_argument('--rescale_timesteps', default=True, help='rescal timesteps')
    parser.add_argument('--ctx_basket', type=int, default=5)
    parser.add_argument('--if_basket_anisotropic_noise', type=int, default=0) 
    
    # diffusion model of item-level args:
    parser.add_argument('--h1', type=int, default=64)    
    parser.add_argument('--h2', type=int, default=16)
    parser.add_argument('--diffusion_steps_item', type=int, default=64, help='Diffusion step of item-level') 
    parser.add_argument('--noise_schedule_item', default='trunc_lin', help='Beta generation')  ## cosine, linear, trunc_cos, trunc_lin, pw_lin, sqrt
    parser.add_argument('--if_item_anisotropic_noise', type=int, default=0) 
    parser.add_argument('--k_sigma', type=float, default=0.05)
    

    config = parser.parse_args()

    same_seeds(config.seed) # 4321
    device = torch.device(f'cuda:{config.gpu}' if torch.cuda.is_available() else 'cpu')
    config.device = device

    print(config)

    dataset = dataLoader(config)
    if config.isTrain:
        config.padIdx = dataset.numItemsTrain
    else:
        config.padIdx = dataset.numItemsTest


    print('start training')
    training(dataset, config, device)
