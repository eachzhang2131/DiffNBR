import numpy as np


def generateBatchSamples(dataLoader, batchIdx, config, isEval):
    samples, sampleLen, userhis, itemhis, target = dataLoader.batchLoader(batchIdx, config.isTrain, isEval)

    maxLenSeq = max([len(userLen) for userLen in sampleLen])
    maxLenBas = max([max(userLen) for userLen in sampleLen])  # max length of seq basket
    maxLenTar = max([len(tgt) for tgt in target])
    maxLenBas = max(maxLenBas, maxLenTar)

    # pad users
    paddedSamples = []
    paddedDecays = []
    lenList = []
    mask_basket = []
    mask_item = []
    paddedTarget = []
    for user in samples:
        trainU = user[:-1]

        paddedU = []
        decayU = []
        maskU_basket = []
        maskU_item = []
        lenList.append([len(trainU) - 1])
        decayNum = len(trainU) - 1
        for eachBas in trainU:
            paddedBas = eachBas + [config.padIdx] * (maxLenBas - len(eachBas))
            paddedU.append(paddedBas)  # [batch, maxLenBas]
            decayU.append(config.decay ** decayNum)
            decayNum -= 1
            maskU_basket.append(1)
            maskU_item_bas = [1] * len(eachBas) + [0] * (maxLenBas - len(eachBas))
            maskU_item.append(maskU_item_bas)
        
        num_padded = maxLenSeq - len(paddedU)
        if num_padded > 0:
            paddedU += [[config.padIdx] * maxLenBas] * num_padded
            decayU += [0] * num_padded
            maskU_basket += [0] * num_padded
            maskU_item += [[0] * maxLenBas] * num_padded
        
        paddedSamples.append(paddedU)  # [batch, maxLenSeq, maxLenBas]
        paddedDecays.append(decayU)  # [batch, maxLenSeq] 
        mask_basket.append(maskU_basket) # [batch, maxLenSeq]
        mask_item.append(maskU_item) # [batch, maxLenSeq, maxLenBas]

    for tgt in target:
        paddedT = tgt + [config.padIdx] * (maxLenBas - len(tgt))
        paddedTarget.append(paddedT)
    return np.asarray(paddedSamples), np.asarray(paddedDecays).reshape(len(samples), -1, 1), userhis, itemhis, target, np.asarray(paddedTarget), np.asarray(mask_basket), np.asarray(mask_item), maxLenSeq, maxLenBas
