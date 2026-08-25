from utils import *
from evaluation import evaluate_ranking
import random
import time
from model import Model
import torch
from torch.autograd import grad
from torch.cuda.amp import autocast, GradScaler

import matplotlib.pyplot as plt
import tensorboardX
import gc
from tqdm import tqdm


def training(dataLoader, config, device):

    writer = {
        'train': tensorboardX.SummaryWriter(log_dir = 'runs/'+ config.dataset +'/tmp/train'),
        'valid': tensorboardX.SummaryWriter(log_dir = 'runs/'+ config.dataset +'/tmp/val')
    }

    if config.isTrain:
        numUsers = dataLoader.numTrain
        numItems = dataLoader.numItemsTrain
    else:
        numUsers = dataLoader.numTrainVal
        numItems = dataLoader.numItemsTest

    if numUsers % config.batch_size == 0:
        numBatch = numUsers // config.batch_size
    else:
        numBatch = numUsers // config.batch_size + 1
    idxList = [i for i in range(numUsers)]

    model = Model(config, numItems).to(device)# .to(torch.float16)
    model.initialize_weights()

    if config.isPretrain:
        model.load_state_dict(torch.load('saved-model/' + config.dataset + '/best-model.pt'))
        print("Load pretrain model from {}".format('saved-model/' + config.dataset + '/best-model.pt'))

    if config.opt == 'Adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.l2)
    elif config.opt == 'Adagrad':
        optimizer = torch.optim.Adagrad(model.parameters(), lr=config.lr, weight_decay=config.l2)
    elif config.opt == 'SGD':
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9)
    elif config.opt == 'RMSprop':
        optimizer = torch.optim.RMSprop(model.parameters(), lr=0.01, alpha=0.99, eps=1e-08, weight_decay=0, momentum=0,
                                        centered=False)


    best_ndcg_5 = 0
    best_ndcg_10 = 0 # early stopping
    best_recall_5 = 0
    best_recall_10 = 0
    best_epoch = 0

    # scaler = GradScaler()

    for epoch in range(config.epochs):
        random.seed(1234)
        random.shuffle(idxList)
        timeEpStr = time.time()
        epochLoss = 0
        epochLoss_ce = 0
        epochLoss_cl = 0
        epochLoss_diff_item = 0
        epochLoss_HSIC_item = 0
        epochLoss_diff_basket = 0
        epochLoss_HSIC_basket = 0
        epochLoss_HSIC = 0

        for batch in range(numBatch):
        # for batch in tqdm(range(numBatch), desc="Processing Batches"):
            start = config.batch_size * batch
            end = min(numUsers, start + config.batch_size)

            batchList = idxList[start:end]

            
            samples, decays, userhis, itemhis, target_list, target_pad, mask_basket, mask_item, L, B = generateBatchSamples(dataLoader,
                                                                             batchList,
                                                                             config,
                                                                             isEval=0)
            samples = torch.from_numpy(samples).type(torch.LongTensor).to(device)
            decays = torch.from_numpy(decays).type(torch.FloatTensor).to(device)# .half()
            userhis = torch.from_numpy(userhis).type(torch.FloatTensor).to(device)# .half()
            
            itemhis = torch.from_numpy(itemhis).type(torch.FloatTensor).to(device)# .half()
            target_pad = torch.from_numpy(target_pad).type(torch.LongTensor).to(device)
            # target_pad = torch.from_numpy(target_pad).type(torch.FloatTensor).to(device).half()
            # mask_basket = torch.from_numpy(mask_basket).type(torch.FloatTensor).to(device)# .half()
            # mask_item = torch.from_numpy(mask_item).type(torch.FloatTensor).to(device)# .half()
            mask_basket = torch.from_numpy(mask_basket).type(torch.bool).to(device)
            mask_item = torch.from_numpy(mask_item).type(torch.bool).to(device)

            model.train()

            # with torch.autograd.detect_anomaly():
            # with autocast():
            loss_ce, loss_diff_item, loss_diff_basket, loss_HSIC, scores = model.forward(samples, decays, userhis, itemhis, target_pad, device, mask_basket, mask_item, L, B, isEval=0)
            # loss_HSIC_item,  loss_HSIC_basket

            loss_ce = loss_ce * config.loss_ce_weight
            loss_diff_item = loss_diff_item * config.loss_diff_item_weight
            
            loss_diff_basket = loss_diff_basket * config.loss_diff_basket_weight

            loss_HSIC = loss_HSIC * config.loss_HSIC_weight


            loss = loss_ce + loss_diff_item + loss_diff_basket + loss_HSIC

            epochLoss += loss.item()
            epochLoss_ce += loss_ce.item()
            epochLoss_diff_item += loss_diff_item.item()
            epochLoss_diff_basket += loss_diff_basket.item()
            epochLoss_HSIC += loss_HSIC.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


        epochLoss = epochLoss / float(numBatch)
        epochLoss_ce = epochLoss_ce / float(numBatch)
        epochLoss_diff_item = epochLoss_diff_item / float(numBatch)
        epochLoss_diff_basket = epochLoss_diff_basket / float(numBatch)
        epochLoss_HSIC = epochLoss_HSIC / float(numBatch)

        if config.isTensorboard:
            writer['train'].add_scalar('loss_total', epochLoss, epoch)
            writer['train'].add_scalar('loss_ce', epochLoss_ce, epoch)
            writer['train'].add_scalar('loss_diff_item', epochLoss_diff_item, epoch)
            writer['train'].add_scalar('loss_diff_basket', epochLoss_diff_basket, epoch)

        timeEpEnd = time.time()
        torch.cuda.empty_cache()
        gc.collect()

        if epoch % config.evalEpoch == 0:
            timeEvalStar = time.time()
            print("start evaluation")

            model.eval()
            recall, ndcg = evaluate_ranking(model, dataLoader, config, device, config.isTrain, epoch, writer['valid'])
            timeEvalEnd = time.time()
            output_str = "epoch %d    recall@5=%.6f, recall@10=%.6f, recall@20=%.6f, recall@40=%.6f, ndcg@5=%.6f, ndcg@10=%.6f, ndcg@20=%.6f, ndcg@40=%.6f, [%.1f s]" % (epoch+1, recall[0], recall[1], recall[2], recall[3], ndcg[0], ndcg[1], ndcg[2], ndcg[3], timeEvalEnd - timeEvalStar)
            print("time: %.1f, loss_total: %.3f, loss_ce: %.3f, loss_diff_item: %.3f, loss_HSIC: %.3f, loss_diff_basket: %.3f" % (timeEpEnd - timeEpStr, epochLoss, epochLoss_ce, epochLoss_diff_item, epochLoss_HSIC, epochLoss_diff_basket)) # , epochLoss_HSIC_item, epochLoss_HSIC_basket, epochLoss_cl
            print(output_str)
            
        if config.isTensorboard:       
            writer['valid'].add_scalar('recall@5', recall[0], epoch)
            writer['valid'].add_scalar('recall@10', recall[1], epoch)
            writer['valid'].add_scalar('recall@20', recall[2], epoch)
            writer['valid'].add_scalar('recall@40', recall[3], epoch)
            writer['valid'].add_scalar('ndcg@5', ndcg[0], epoch)
            writer['valid'].add_scalar('ndcg@10', ndcg[1], epoch)
            writer['valid'].add_scalar('ndcg@20', ndcg[2], epoch)
            writer['valid'].add_scalar('ndcg@40', ndcg[3], epoch)

        if ndcg[1] > best_ndcg_10:
            best_ndcg_5 = ndcg[0]
            best_ndcg_10 = ndcg[1]
            best_ndcg_20 = ndcg[2]
            best_ndcg_40 = ndcg[3]
            best_recall_5 = recall[0]
            best_recall_10 = recall[1]
            best_recall_20 = recall[2]
            best_recall_40 = recall[3]
            best_epoch = epoch + 1
            patience = 0
            print("***Best epoch %d: recall@5=%.6f, recall@10=%.6f, recall@20=%.6f, recall@40=%.6f, ndcg@5=%.6f, ndcg@10=%.6f, ndcg@20=%.6f, ndcg@40=%.6f" % (best_epoch, best_recall_5, best_recall_10, best_recall_20, best_recall_40, best_ndcg_5, best_ndcg_10, best_ndcg_20, best_ndcg_40))

        
        else:
            patience += 1
            if patience == config.patience:
                print("Early stopping at epoch %d, patience %d" % (epoch + 1, config.patience))
                break
                
        torch.cuda.empty_cache()
        gc.collect()
                
    print("\nBest epoch %d: recall@5=%.6f, recall@10=%.6f, recall@20=%.6f, recall@40=%.6f, ndcg@5=%.6f, ndcg@10=%.6f, ndcg@20=%.6f, ndcg@40=%.6f" % (best_epoch, best_recall_5, best_recall_10, best_recall_20, best_recall_40, best_ndcg_5, best_ndcg_10, best_ndcg_20, best_ndcg_40))
