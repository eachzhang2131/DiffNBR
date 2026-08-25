import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os

from diff import BasketDiffusionLayer, ItemDiffusionLayer

def kernel_matrix(x, sigma):
    return torch.exp((torch.matmul(x, x.transpose(0,1)) - 1) / sigma)    ### real_kernel

def hsic(Kx, Ky, m):
    # eps = 1e-4
    # Kx = Kx.to(torch.float32) + eps * torch.eye(m, device=Kx.device)
    # Ky = Ky.to(torch.float32) + eps * torch.eye(m, device=Ky.device)
    Kxy = torch.mm(Kx, Ky)# .to(torch.float32)
    h = torch.trace(Kxy) / m ** 2 + torch.mean(Kx) * torch.mean(Ky) - \
        2 * torch.mean(Kxy) / m
    return h * (m / (m - 1)) ** 2

class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias
    
class Model(nn.Module):
    def __init__(self, config, numItems):
        super(Model, self).__init__()

        self.config = config
        self.dim = self.config.dim
        # self.asp = self.config.asp
        # self.ctx = self.config.ctx
        self.h1 = self.config.h1
        self.h2 = self.config.h2
        self.numItems = numItems

        self.itemEmb = nn.Embedding(numItems + 1, self.dim, padding_idx=config.padIdx)

        self.h1_numItems = nn.Linear(self.h1, numItems)
        self.h2_numItems = nn.Linear(self.h2, numItems)
        self.numItems_h1 = nn.Linear(numItems, self.h1)
        self.numItems_h2 = nn.Linear(numItems, self.h2)

        self.asp_h1_h2 = nn.Linear(self.h1, self.h2)
        self.dim_h1_too = nn.Linear(self.dim, self.h1)
        self.dim_h1_five = nn.Linear(self.dim, self.h1)
        self.d_h1_u = nn.Linear(self.dim, self.h1)
        self.d_h2_u = nn.Linear(self.dim, self.h2)
        self.d_h1_target = nn.Linear(self.dim, self.h1)
        self.d_h2_target = nn.Linear(self.dim, self.h2)
        
        self.h1_d_item = nn.Linear(self.h1, self.dim)
        self.h2_d_item = nn.Linear(self.h2, self.dim)
        self.gate_h1_1 = nn.Linear(self.h1, 1)
        self.gate_h2_1 = nn.Linear(self.h2, 1)
        self.mapping_layer = nn.Linear(self.h1, self.dim)  # Adjust dimensions as needed

        self.h1_h2 = nn.Linear(self.h1, self.h2)
        self.h2_h1 = nn.Linear(self.h2, self.h1)

        # Initialize the diffusion models here
        self.diff_model_item = ItemDiffusionLayer(self.config)
        self.diff_model_basket = BasketDiffusionLayer(self.config)

        # self.embed_dropout = nn.Dropout(0.3)
        self.dropout_item = self.config.dropout_item
        self.dropout_basket = self.config.dropout_basket
        self.LayerNorm = LayerNorm(self.h1, eps=1e-6)

    
    # ablation all
    def forward(self, seq, decay, uHis, iHis, target_pad, device, mask_basket, mask_item, L, B, isEval=0):
        '''
        args:
            seq: [batch, L, B]
            decay: [batch, L]
            uHis/iHis: [batch, numItems]
            target_pad: [batch, B]
            mask_basket: [batch, L]
            mask_item: [batch, L, B]
        '''
        self.batch = seq.shape[0]  # batch
        self.max_seq = L # not equal: seq.shape[1]  # L
        self.max_bas = B # not equal: seq.shape[2]  # B
        self.device = device

        basket_denoised, loss_diff_item = self.ItemDenoiseLayer(seq, uHis, iHis, target_pad, decay, mask_item, mask_basket, isEval) # [batch, h1] # , loss_hsic_item
        user_denoised, loss_diff_basket = self.BasketDenoiseLayer(seq, uHis, iHis, target_pad, decay, mask_item, mask_basket, isEval) # [batch, h2] # , loss_hsic_basket

        loss_ce, loss_cl, loss_HSIC, scores = self.PredictionLayer(basket_denoised, user_denoised, uHis, decay)

        return loss_ce, loss_diff_item, loss_diff_basket, loss_HSIC, scores # , loss_hsic_item, loss_hsic_basket
    
    def ItemDenoiseLayer(self, seq, uHis, iHis, target_pad, decay, mask_item, mask_basket, isEval=False):
        '''
        args:
            seq: [batch, L, B]
            uHis/iHis: [batch, numItems]
            target_pad: [batch, B]
            decay: [batch, L, 1]
            mask_item: [batch, L, B]
        return:
            basket_denoised: [batch, h1]
            loss_diff_item/loss_hsic_item: [1]
        '''
        target_basket_d = self.TargetItemEmbeddingLayer(target_pad) # [batch, B, d]
        target_basket_h1 = self.d_h1_target(target_basket_d) # [batch, B, d] -> [batch, B, h1]
        target_basket_d = F.dropout(target_basket_h1, p=self.dropout_item)
        target_basket = target_basket_d.sum(dim=1)  # [batch, h1]

        uEmbs, iEmbs = self.ItemEmbeddingLayer(self.batch, seq, uHis, iHis, self.device)  # [batch, L, B, d]
        uEmbsOrigin = self.d_h1_u(uEmbs) # [batch, L, B, d] -> [batch, L, B, h1]
        uEmbsOrigin_decay = uEmbsOrigin * decay.unsqueeze(-1) # [batch, L, B, h1]
        uEmbsOrigin_sum = uEmbsOrigin_decay.sum(dim=1) # [batch, B, h1]
        uEmbsAsp = uEmbsOrigin_sum
        
        uEmbs_d3 = F.dropout(uEmbsAsp, p=self.dropout_item) # [batch, B, h1]
        uEmbsDiff, u_loss_diff_item = self.ItemDiffLayer(uEmbs_d3, target_basket, target_pad, mask_item, mask_basket, decay, isEval) # uEmbsDiff: [batch, h1]

        return uEmbsDiff, u_loss_diff_item # , hsic_loss_item

    def ItemDiffLayer(self, item_embs, target_emb, target_pad, mask_item, mask_basket, decay, isEval=False):
        item_diff = self.diff_model_item(item_embs, mask_item, mask_basket, target_emb, isEval) # [batch, h1]

        self.target_cat = self.TargetCat(target_pad) # [batch, numItems]
        item_diff_loss = self.ItemCELayer(item_diff, self.target_cat, decay)
        
        return item_diff, item_diff_loss

    def TargetCat(self, target):
        target_cat = []
        for i in range(target.size(0)):
            target_counts = torch.bincount(target[i], minlength=self.numItems+1)  # [numItems+1]
            target_numItems = target_counts[:-1].float()  # [numItems]
            target_cat.append(target_numItems)
        target_cat = torch.stack(target_cat, dim=0)  # [batch, numItems]
        # assert target_cat.shape[1] == scores.shape[1]
        target_cat = target_cat.float() # [batch, numItems]
        return target_cat

    def ItemCELayer(self, item_diff, target_cat, decay):
        '''
        args:
            item_diff: [batch, h1]
            target_cat: [batch, numItems]
            decay: [batch, L, 1]
        '''
        item_diff_d = self.h1_d_item(item_diff)  # [batch, h1] -> [batch, d]
        scores = torch.mm(item_diff_d, self.itemEmb.weight[:-1, :].t())  # [batch, d] * [d, numItems] -> [batch, numItems]
        
        scores = torch.sigmoid(scores) # [batch, numItems]
        eps = 1e-10
        item_diff_loss = -(torch.log(scores + eps) * target_cat * self.config.ce_m + 
                        torch.log(1 - scores + eps) * (1 - target_cat) * self.config.ce_n).sum(-1).mean()
        return item_diff_loss

    def BasketDenoiseLayer(self, seq, uHis, iHis, target_pad, decay, mask_item, mask_basket, isEval=False):
        '''
        args:
            seq: [batch, L, B]
            uHis/iHis: [batch, numItems]
            target_pad: [batch, B]
            decay: [batch, L, 1]
            mask_item: [batch, L, B]
        return:
            user_denoised: [batch, h2]
            loss_diff_basket/loss_hsic_basket: [1]
        '''
        target_basket_d = self.TargetBasketEmbeddingLayer(target_pad) # [batch, B, d]
        target_basket_h2 = self.d_h2_target(target_basket_d) # [batch, B, d] -> [batch, B, h2]
        target_basket_d = F.dropout(target_basket_h2, p=self.dropout_basket)
        target_basket = target_basket_d.sum(dim=1)  # [batch, h2]

        uEmbs, iEmbs = self.ItemEmbeddingLayer(self.batch, seq, uHis, iHis, self.device)  # [batch, L, B, d]
        uEmbsOrigin = self.d_h2_u(iEmbs) # [batch, L, B, d] -> [batch, L, B, h2]
        
        uEmbsOrigin_sum = uEmbsOrigin.sum(dim=2) # [batch, L, h2]
        
        uEmbsAsp = uEmbsOrigin_sum
        
        uEmbs_d3 = F.dropout(uEmbsAsp, p=self.dropout_basket) # [batch, L, h2]
        uEmbsDiff, u_loss_diff_item = self.BasketDiffLayer(uEmbs_d3, target_basket, target_pad, mask_item, mask_basket, decay, isEval) # uEmbsDiff: [batch, h2]

        return uEmbsDiff, u_loss_diff_item # , hsic_loss_item

    def BasketDiffLayer(self, basket_embs, target_emb, target_pad, mask_item, mask_basket, decay, isEval=False):
        '''
        args:
            basket_embs: [batch, L, h2]
            target_emb: [batch, h2]
            target_pad: [batch, B]
            mask_item: [batch, L, B]
            mask_basket: [batch, L]
            decay: [batch, L, 1]
        return:
            basket_diff: [batch, h2]
            basket_diff_loss: [1]
        '''
        basket_diff = self.diff_model_basket(basket_embs, mask_item, mask_basket, target_emb, isEval) # [batch, h2]

        self.target_cat = self.TargetCat(target_pad) # [batch, numItems]
        basket_diff_loss = self.BasketCELayer(basket_diff, self.target_cat, decay)
        
        return basket_diff, basket_diff_loss
    
    def BasketCELayer(self, basket_diff, target_cat, decay):
        '''
        args:
            basket_diff: [batch, h2]
            target_cat: [batch, numItems]
            decay: [batch, L, 1]
        '''
        basket_diff_d = self.h2_d_item(basket_diff)  # [batch, h2] -> [batch, d]
        scores = torch.mm(basket_diff_d, self.itemEmb.weight[:-1, :].t())  # [batch, d] * [d, numItems] -> [batch, numItems]
         
        scores = torch.sigmoid(scores) # [batch, numItems]
        eps = 1e-10
        basket_diff_loss = -(torch.log(scores + eps) * target_cat * self.config.ce_m + 
                        torch.log(1 - scores + eps) * (1 - target_cat) * self.config.ce_n).sum(-1).mean()
        return basket_diff_loss
    
    def ItemEmbeddingLayer(self, batch, seq, uHis, iHis, device):
        '''
        input:
            seq [batch, L, B]
        output:
            userEmbs [batch, L, B, d]
            itemEmbs [batch, L, B, d]
        '''
        embs = self.itemEmb(seq)  # nn.Embedding, [batch, L, B, d]
        embs = F.normalize(embs, p=2, dim=-1)

        # [batch*max_num_seq*max_bas]
        row = torch.arange(batch).repeat(self.max_seq * self.max_bas, 1).transpose(0, 1).reshape(-1) # [batch*L*B]
        col = seq.reshape(len(seq), -1).reshape(-1)  # [batch*L*B]

        # padded = torch.zeros(batch, 1).to(device)  # [batch, 1]
        padded = torch.zeros(batch, 1).fill_(0).to(device)  # [batch, 1]
        userHis = torch.cat((uHis, padded), dim=1)  # [batch, numItems+1]
        itemHis = torch.cat((iHis, padded), dim=1)  # [batch, numItems+1]

        uMatrix = userHis[row, col].reshape(batch, self.max_seq, -1, 1)  # [batch, L, B, 1]
        iMatrix = itemHis[row, col].reshape(batch, self.max_seq, -1, 1)  # [batch, L, B, 1]

        uEmbs = embs * uMatrix
        iEmbs = embs * iMatrix

        return uEmbs, iEmbs
    
    def TargetItemEmbeddingLayer(self, target_pad):
        # Get item embeddings
        mask = target_pad != self.config.padIdx # [batch, B]
        target_item_emb = self.itemEmb(target_pad)  # [batch, B, dim]
        target_item_emb = target_item_emb * mask.unsqueeze(-1)  # [batch, B, dim]
        # return target_emb.sum(dim=1)  # [batch, dim]
        return target_item_emb # [batch, B, dim]
    
    def TargetBasketEmbeddingLayer(self, target_pad):

        # Get item embeddings
        mask = target_pad != self.config.padIdx # [batch, B]
        target_item_emb = self.itemEmb(target_pad)  # [batch, B, dim]
        target_item_emb = target_item_emb * mask.unsqueeze(-1)  # [batch, B, dim]
        # return target_emb.sum(dim=1)  # [batch, dim]
        return target_item_emb # [batch, B, dim]


    def PredictionLayer(self, uuAsp, iiAsp, his, decay):
        '''
        args:
            uuAsp: [batch, h1]
            iiAsp: [batch, h2]
            decay: [batch, L, 1]
        '''
        uInterest = torch.tanh(self.h1_h2(uuAsp))  # [batch, h2]
        iInterest = torch.tanh(iiAsp)  # [batch, h2]

        Interest = torch.cat([uInterest.unsqueeze(2), iInterest.unsqueeze(2)], dim=2)  # [batch, h2, 2]
        Interests = torch.sum(Interest, dim=2)  # [batch, h2]

        scores_trans = self.h2_numItems(Interests)  # [batch, h2] -> [batch, numItems]
        scores_trans = torch.sigmoid(scores_trans)  # [batch, numItems]
        hisEmb = self.numItems_h2(his)  # [batch, numItems] -> [batch, h2]
        gate_1 = self.gate_h2_1(hisEmb)
        gate_2 = self.gate_h2_1(Interests)
        gate = torch.sigmoid(gate_1 + gate_2)
        # gate = 1
        scores = gate * scores_trans + (1 - gate) * his  # [batch, numItems]
        scores = scores / math.sqrt(self.dim)

        eps = 1e-10
        loss_ce = -(torch.log(scores + eps) * self.target_cat * self.config.ce_m +                 # target, scores: [batch_size, num_items]
                    torch.log(1 - scores + eps) * (1 - self.target_cat) * self.config.ce_n).sum(-1).mean()
            
        input_x = hisEmb # [batch, h2]
        input_y = Interests # [batch, h2]
        input_x = F.normalize(input_x, p=2, dim=1)
        input_y = F.normalize(input_y, p=2, dim=1)
        k_x = kernel_matrix(input_x, self.config.k_sigma)
        k_y = kernel_matrix(input_y, self.config.k_sigma)
        loss_HSIC = hsic(k_x, k_y, input_x.size(0)) 

        return loss_ce, loss_HSIC, loss_HSIC, scores

    def sim(self, z1: torch.Tensor, z2: torch.Tensor):
        z1 = F.normalize(z1)
        z2 = F.normalize(z2)
        return torch.mm(z1, z2.t())

    def cl_loss(self, z1: torch.Tensor, z2: torch.Tensor):
        tau = 0.6
        f = lambda x: torch.exp(x / tau)

        refl_sim = f(self.sim(z1, z1))
        between_sim = f(self.sim(z1, z2))
        return -torch.log(between_sim.diag() / (refl_sim.sum(1) + between_sim.sum(1) - refl_sim.diag()))


    def ItemBPRLayer(self, diff_rep, seq, target, mask_basket):
        """
        Optimized ItemBPRLayer function with global negative sampling.
        Args:
            diff_rep: [batch_size, L, h1]
            seq: [batch_size, L, B]
            target: [batch_size, num_items]
            mask_basket: [batch_size, L]
            itemEmbs: nn.Embedding, [num_items + 1, dim]
        Returns:
            loss: Scalar tensor representing the combined BPR and diversity loss.
        """
        batch_size, L, h1 = diff_rep.size()
        num_items = target.size(1)  # Total number of items

        # Initialize losses
        bpr_loss = 0.0
        diversity_loss = 0.0
        num_baskets = 0

        # Get item embeddings
        item_embs = self.itemEmb.weight[:-1]  # Exclude padding index; [num_items, h1]
        item_embs = F.normalize(item_embs, p=2, dim=1)
        # Positive item mask and embedding
        pos_mask = target > 0  # Shape: [batch_size, num_items]
        pos_indices = pos_mask.nonzero(as_tuple=False)  # [num_pos_items, 2]
        pos_item_embs = item_embs[pos_indices[:, 1]]  # [num_pos_items, h1]

        # Global negative sampling
        neg_candidates = (~pos_mask).nonzero(as_tuple=False)[:, 1]  # [total_neg_items]
        neg_items = neg_candidates[torch.randint(0, neg_candidates.numel(), (batch_size,))]  # Randomly sample negatives

        # Embeddings for negative items
        neg_item_embs = item_embs[neg_items]  # [batch_size, h1]

        # Loop over the batch for valid baskets
        for i in range(batch_size):
            valid_baskets = mask_basket[i].nonzero(as_tuple=False).squeeze(1)
            if valid_baskets.numel() == 0:
                continue  # Skip if no valid baskets

            # Basket embeddings
            basket_embs = diff_rep[i, valid_baskets]  # [num_valid_baskets, h1]

            # Compute scores
            pos_scores = basket_embs @ pos_item_embs.T  # [num_valid_baskets, num_pos_items]
            neg_scores = basket_embs @ neg_item_embs[i].unsqueeze(0).T  # [num_valid_baskets, 1]

            # BPR Loss
            bpr_loss_batch = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
            bpr_loss += bpr_loss_batch

            # Diversity Loss
            if valid_baskets.numel() > 1:
                basket_embs_norm = F.normalize(basket_embs, p=2, dim=1)
                similarity_matrix = basket_embs_norm @ basket_embs_norm.T
                diversity_loss += (similarity_matrix.sum() - valid_baskets.numel()) / (valid_baskets.numel() * (valid_baskets.numel() - 1))

            num_baskets += valid_baskets.numel()

        # Normalize losses
        bpr_loss /= max(num_baskets, 1)
        diversity_loss /= max(num_baskets, 1)

        return bpr_loss + diversity_loss


    def HSICLossLayer(self, uEmbsAsp, uEmbs, mask_item):
        '''
        args:
            uEmbsAsp: [batch, L, h1]
            uEmbs: [batch, L, B, d]
            mask_item: [batch, L, B]
        return:
            uEmbsOrigin: [batch, L, h1]
            HSICloss: [1]
        '''
        batch, L = uEmbs.size(0), uEmbs.size(1)
        uEmbs = self.dim_h1_five(uEmbs)  # [batch, L, B, h1]
        mask_item_expanded = mask_item.unsqueeze(-1) # [batch, L, B] -> [batch, L, B, 1]
        uEmbs_masked = uEmbs * mask_item_expanded  # [batch, L, B, h1] * [batch, L, B, 1] -> [batch, L, B, h1]
        valid_basket_count = mask_item.sum(dim=2, keepdim=True) # [batch, L, h1]
        uEmbsOrigin = uEmbs_masked.sum(dim=2) / (valid_basket_count + 1e-9)

        input_x = uEmbsAsp.view(batch * L, -1)  # [batch, L, h1] -> [batch*L, h1]
        input_y = uEmbsOrigin.view(batch * L, -1)  # [batch, L, h1] -> [batch*L, h1]
        input_x = F.normalize(input_x, p=2, dim=1)
        input_y = F.normalize(input_y, p=2, dim=1)
        Kx = kernel_matrix(input_x, self.config.k_sigma)
        Ky = kernel_matrix(input_y, self.config.k_sigma)
        loss_hsic = hsic(Kx, Ky, batch * L)
        return uEmbsOrigin, loss_hsic

    def initialize_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.uniform_(module.weight, a=-0.05, b=0.05) 

    