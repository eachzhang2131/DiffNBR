# DiffNBR

This repository contains Pytorch implementation of DiffNBR: Spatio-Temporal Diffusion with Information Bottleneck for Next-Basket Recommendation

# Environments

* torch2.4.1+cu118
* python 3.10.4
* numpy 1.24.4
* scipy 1.8.1
* scikit-learn 1.1.0

# Running the code

```bash
cd src
python -u main.py --dataset Instacart --batch_size 128 --decay 1.0 --diffusion_steps_item 16 --dropout_diff 0.5 --ctx_basket 9 --num_block 6 --k_sigma 0.1 --dropout_basket 0.5 --diffusion_steps_basket 16 --dropout_item 0 --l2 1e-1 --lr 1e-4 --dim 32 --h1 64 --h2 16 
python -u main.py --dataset Dunnhumby --batch_size 128 --decay 0.4 --diffusion_steps_item 64 --dropout_diff 0 --ctx_basket 5 --num_block 8 --k_sigma 0.05 --dropout_basket 0 --diffusion_steps_basket 128 --dropout_item 0.3 --l2 1e-4 --lr 1e-3 --dim 32 --h1 64 --h2 16
```
