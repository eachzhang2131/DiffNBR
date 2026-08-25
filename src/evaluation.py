import torch
import numpy as np
import math
from utils import generateBatchSamples

from torch.cuda.amp import autocast


def evaluate_ranking(model, dataLoader, config, device, isTrain, epoch, valid_writer):
    evalBatchSize = config.batch_size

    if isTrain:
        numUser = dataLoader.numValid
    else:
        numUser = dataLoader.numTest

    if numUser % config.batch_size == 0:
        numBatch = numUser // evalBatchSize
    else:
        numBatch = numUser // evalBatchSize + 1

    idxList = [i for i in range(numUser)]

    Recall = []
    NDCG = []
    epochLoss = 0
    epochLoss_ce = 0
    epochLoss_cl = 0
    epochLoss_diff_item = 0
    epochLoss_HSIC_item = 0
    epochLoss_diff_basket = 0
    epochLoss_HSIC_basket = 0

    for batch in range(numBatch):
        start = batch * evalBatchSize
        end = min(batch * evalBatchSize + evalBatchSize, numUser)

        batchList = idxList[start:end]

        samples, decays, userhis, itemhis, target_list, target_pad,  mask_basket, mask_item, L, B = generateBatchSamples(dataLoader, batchList, config, isEval=1)

        samples = torch.from_numpy(samples).type(torch.LongTensor).to(device)
        decays = torch.from_numpy(decays).type(torch.FloatTensor).to(device)# .half()
        userhis = torch.from_numpy(userhis).type(torch.FloatTensor).to(device)# .half()
        itemhis = torch.from_numpy(itemhis).type(torch.FloatTensor).to(device)# .half()
        target_pad = torch.from_numpy(target_pad).type(torch.LongTensor).to(device)
        mask_basket = torch.from_numpy(mask_basket).type(torch.bool).to(device)
        mask_item = torch.from_numpy(mask_item).type(torch.bool).to(device)

        
        with torch.no_grad():
            loss_ce, loss_diff_item, loss_diff_basket, loss_HSIC, scores = model.forward(samples, decays, userhis, itemhis, target_pad, device, mask_basket, mask_item, L, B, isEval=1)
        predIdx = torch.topk(scores, 50, largest=True)[1]
        predIdx = predIdx.cpu().data.numpy().copy()
        

        if batch == 0:
            predIdxArray = predIdx
            targetList = target_list
        else:
            predIdxArray = np.append(predIdxArray, predIdx, axis=0)
            targetList += target_list

        loss_ce = loss_ce * config.loss_ce_weight
        loss_diff_item = loss_diff_item * config.loss_diff_item_weight
        
        loss_diff_basket = loss_diff_basket * config.loss_diff_basket_weight

        loss_HSIC = loss_HSIC * config.loss_HSIC_weight


        loss = loss_ce + loss_diff_item + loss_diff_basket + loss_HSIC 
        
        epochLoss += loss.item()
        epochLoss_ce += loss_ce.item()
        epochLoss_diff_item += loss_diff_item.item()
        epochLoss_diff_basket += loss_diff_basket.item()
    
    epochLoss = epochLoss / float(numBatch)
    epochLoss_ce = epochLoss_ce / float(numBatch)
    epochLoss_diff_item = epochLoss_diff_item / float(numBatch)
    epochLoss_diff_basket = epochLoss_diff_basket / float(numBatch)

    if config.isTensorboard:
        valid_writer.add_scalar('loss_total', epochLoss, epoch)
        valid_writer.add_scalar('loss_ce', epochLoss_ce, epoch)
        valid_writer.add_scalar('loss_diff_item', epochLoss_diff_item, epoch)
        valid_writer.add_scalar('loss_diff_basket', epochLoss_diff_basket, epoch)


    for k in [5, 10, 20, 40]:
        recall = calRecall(targetList, predIdxArray, k)
        Recall.append(recall)
        NDCG.append(calNDCG(targetList, predIdxArray, k))
    return Recall, NDCG


def calRecall(target, pred, k):
    assert len(target) == len(pred)
    sumRecall = 0
    for i in range(len(target)):
        gt = set(target[i])
        ptar = set(pred[i][:k])

        if len(gt) == 0:
            print('Error')

        sumRecall += len(gt & ptar) / float(len(gt))

    recall = sumRecall / float(len(target))

    return recall


def calNDCG(target, pred, k):
    assert len(target) == len(pred)
    sumNDCG = 0
    for i in range(len(target)):
        valK = min(k, len(target[i]))
        gt = set(target[i])
        idcg = calIDCG(valK)
        dcg = sum([int(pred[i][j] in gt) / math.log(j + 2, 2) for j in range(k)])
        sumNDCG += dcg / idcg

    return sumNDCG / float(len(target))


# the gain is 1 for every hit, and 0 otherwise
def calIDCG(k):
    return sum([1.0 / math.log(i + 2, 2) for i in range(k)])
