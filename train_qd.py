import os
import sys
import random
import time
from datetime import datetime
import numpy as np
import math
import argparse

random.seed(42)
from tqdm import tqdm

import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(message)s")
from tensorboardX import SummaryWriter  # install tensorboardX (pip install tensorboardX) before importing this package

import torch
from pprint import pprint
import models, configs, data_loader
from modules import get_cosine_schedule_with_warmup
from utils import similarity, normalize
from data_loader import *
import torch.nn as nn
import torch.nn.functional as F
import torchwordemb
import pdb

try:
    import nsml
    from nsml import DATASET_PATH, IS_ON_NSML, SESSION_NAME
except:
    IS_ON_NSML = False


class L2Loss(nn.Module):
    def __init__(self):
        super(L2Loss, self).__init__()
        self.loss = nn.MSELoss()
        self.register_buffer('target', torch.tensor(0.0))

    def get_target_tensor(self, input):
        target_tensor = self.target

        return target_tensor.expand_as(input)

    def __call__(self, input):
        target_tensor = self.get_target_tensor(input)
        return self.loss(input, target_tensor)


class GEN(nn.Module):
    """docstring for GEN"""

    def __init__(self, G_w1, G_w2, G_b1, G_b2, temperature):
        super(GEN, self).__init__()
        self.G_w1 = G_w1
        self.G_w2 = G_w2
        self.G_b1 = G_b1
        self.G_b2 = G_b2
        self.temperature = temperature

    def pred_score(self, query, des):
        return F.cosine_similarity(query, des) / self.temperature

    def forward(self, query, des, sample_index, reward, important_sampling):
        softmax_score = F.softmax(self.pred_score(query, des).view(1, -1), -1)
        gan_prob = torch.gather(softmax_score.view(-1), 0, sample_index).clamp(min=1e-8)
        loss = -torch.mean(torch.log(gan_prob) * reward.view(-1) * important_sampling.view(-1))
        return loss


class DIS(nn.Module):
    def __init__(self, D_w1, D_w2, D_b1, D_b2):
        super(DIS, self).__init__()
        self.D_w1 = D_w1
        self.D_w2 = D_w2
        self.D_b1 = D_b1
        self.D_b2 = D_b2

    def pred_score(self, query, des):
        self.score = F.cosine_similarity(query, des)
        return self.score.view(-1, 1)

    def get_reward(self, query, des):
        reward = (torch.sigmoid(self.pred_score(query, des)) - 0.3986) * 2
        # reward = (self.pred_score(query, des) - 0.3986) * 2

        return reward

    def forward(self, query, des, pred_data_label):
        loss = F.binary_cross_entropy_with_logits(self.pred_score(query, des), pred_data_label.view(-1, 1).float(),
                                                  reduction="mean")
        return loss


def bind_nsml(model, **kwargs):
    if type(model) == torch.nn.DataParallel: model = model.module

    def infer(raw_data, **kwargs):
        pass

    def load(path, *args):
        global global_step
        state = torch.load(os.path.join(path, 'model.pt'))
        model.load_state_dict(state['model'])
        global_step = state['step']
        if 'optimizer' in state and optimizer:
            optimizer.load_state_dict(state['optimizer'])
        logger.info(f'Load checkpoints...!{path}')

    def save(path, *args):
        global global_step
        state = {
            'model': model.state_dict(),
            'step': global_step
        }
        torch.save(state, os.path.join(path, 'model.pt'))
        logger.info(f'Save checkpoints...!{path}')

    # function in function is just used to divide the namespace.
    nsml.bind(save=save, load=load, infer=infer)


def train(args):
    if args.timestamp > 0:
        timestamp = args.timestamp
    else:
        timestamp = datetime.now().strftime('%Y%m%d%H%M')
    # make output directory if it doesn't already exist
    os.makedirs(f'./output/{args.model}/{args.dataset}/{timestamp}/models', exist_ok=True)
    os.makedirs(f'./output/{args.model}/{args.dataset}/{timestamp}/tmp_results', exist_ok=True)

    fh = logging.FileHandler(f"./output/{args.model}/{args.dataset}/{timestamp}/logs.txt")
    # create file handler which logs even debug messages
    logger.addHandler(fh)  # add the handlers to the logger

    tb_writer = SummaryWriter(f"./output/{args.model}/{args.dataset}/{timestamp}/logs/") if args.visual else None

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    FEATURE_SIZE = 512
    HIDDEN_SIZE = 512
    WEIGHT_DECAY = 0.01
    D_LEARNING_RATE = 0.001
    G_LEARNING_RATE = 0.001
    TEMPERATURE = 0.2
    LAMBDA = 0.5
    sample_frac = 8
    neg_number = 3
    offset_d = 1
    offset_g = 1

    # models
    G_w1 = torch.autograd.Variable((torch.ones(FEATURE_SIZE * 2, HIDDEN_SIZE)).to(device), requires_grad=True)
    G_w2 = torch.autograd.Variable((torch.ones(HIDDEN_SIZE, 1)).to(device), requires_grad=True)
    G_b1 = torch.autograd.Variable(torch.zeros(HIDDEN_SIZE).to(device), requires_grad=True)
    G_b2 = torch.autograd.Variable(torch.zeros(1).to(device), requires_grad=True)

    # the hyperparameter in D
    D_w1 = torch.autograd.Variable((torch.ones(FEATURE_SIZE * 2, HIDDEN_SIZE)).to(device), requires_grad=True)
    D_w2 = torch.autograd.Variable((torch.ones(HIDDEN_SIZE, 1)).to(device), requires_grad=True)
    D_b1 = torch.autograd.Variable(torch.zeros(HIDDEN_SIZE).to(device), requires_grad=True)
    D_b2 = torch.autograd.Variable(torch.zeros(1).to(device), requires_grad=True)

    criterion = L2Loss()
    criterion.to(device)

    generator = GEN(G_w1, G_w2, G_b1, G_b2, TEMPERATURE)
    generator.to(device)
    discriminator = DIS(D_w1, D_w2, D_b1, D_b2)
    discriminator.to(device)

    DG_param = [G_w1, G_w2, G_b1, G_b2, D_w1, D_w2, D_b1, D_b2]

    G_params = list(generator.parameters()) + [G_w1, G_w2, G_b1, G_b2]
    optimizer_G = torch.optim.SGD(G_params, lr=G_LEARNING_RATE, momentum=0.9)
    D_params = list(discriminator.parameters()) + [D_w1, D_w2, D_b1, D_b2]
    optimizer_D = torch.optim.SGD(D_params, lr=D_LEARNING_RATE, momentum=0.9)

    config = getattr(configs, 'config_' + args.model)()
    if args.automl:
        config.update(vars(args))
    print(config)

    ###############################################################################
    # Load data
    ###############################################################################
    data_path = DATASET_PATH + "/train/" if IS_ON_NSML else args.data_path + args.dataset + '/'
    train_set = eval(config['dataset_name'])(data_path, config['train_name'], config['name_len'],
                                             config['train_api'], config['api_len'],
                                             config['train_tokens'], config['tokens_len'],
                                             config['train_desc'], config['desc_len'])
    valid_set = eval(config['dataset_name'])(data_path,
                                             config['valid_name'], config['name_len'],
                                             config['valid_api'], config['api_len'],
                                             config['valid_tokens'], config['tokens_len'],
                                             config['valid_desc'], config['desc_len'])
    data_loader = torch.utils.data.DataLoader(dataset=train_set, batch_size=config['batch_size'],
                                              shuffle=False, drop_last=True, num_workers=1)

    ###############################################################################
    # Define Model
    ###############################################################################
    logger.info('Constructing Model..')
    model = getattr(models, args.model)(config)  # initialize the model

    def save_model(model, ckpt_path):
        torch.save(model.state_dict(), ckpt_path)

    def load_model(model, ckpt_path, to_device):
        assert os.path.exists(ckpt_path), f'Weights not found'
        model.load_state_dict(torch.load(ckpt_path, map_location=to_device))

    if args.reload_from > 0:
        ckpt = f'./output/{args.model}/{args.dataset}/{args.timestamp}/models/step{args.reload_from}.h5'
        load_model(model, ckpt, device)
        logger.info('reloaded model from %s \n' % ckpt)

    if IS_ON_NSML:
        bind_nsml(model)
        if args.pause:
            nsml.paused(locals())

    model.to(device)

    ###############################################################################
    # Prepare the Optimizer
    ###############################################################################

    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': 0.01},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=config['learning_rate'], eps=config['adam_epsilon'])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=config['warmup_steps'],
        num_training_steps=len(data_loader) * config[
            'nb_epoch'])  # do not foget to modify the number when dataset is changed
    if config['fp16']:
        try:
            from apex import amp
        except ImportError:
            raise ImportError("Please install apex from https://www.github.com/nvidia/apex to use fp16 training.")
        model, optimizer = amp.initialize(model, optimizer, opt_level=config['fp16_opt_level'])

    ###############################################################################
    # Training Process
    ###############################################################################
    n_iters = len(data_loader)
    global global_step
    global_step = args.reload_from + 1
    for epoch in range(int(args.reload_from / n_iters) + 1, config['nb_epoch'] + 1):
        print("========%d========\n" % epoch)
        if epoch >= 0:
            print('Training discriminator ...')
            D_epoch = 1
            for d_epoch in range(D_epoch):
                itr_start_time = time.time()
                losses_d = [0.0]
                num_d = 0
                tbar_d = tqdm(data_loader, desc="training discriminator " + str(d_epoch) + " epoch")
                for batch in tbar_d:
                    tbar_d.set_postfix(loss=np.mean(losses_d))
                    tbar_d.update()
                    model.train()
                    batch_gpu = [tensor.to(device) for tensor in batch]
                    # name, name_len, apiseq, api_len, tokens, tok_len, good_desc, good_desc_len, bad_desc, bad_desc_len
                    # here we treat the desc as the q, code as des

                    query = [tensor.to(device) for tensor in batch[6:8]]
                    desc = [tensor.to(device) for tensor in batch[:6]]

                    query_repr = model.desc_encoding(*query)  # [poolsize x hid_size]
                    desc_repr = model.code_encoding(*desc)

                    query_repr = F.normalize(query_repr)
                    desc_repr = F.normalize(desc_repr)
                    # random choose batch_size/sample_frac <q,d> of a batch as positive sample.
                    pos_index_list = np.random.choice(np.asarray(range(0, len(query_repr))),
                                                      size=[int(len(query_repr) / sample_frac)])

                    pred_data = []
                    pred_data_label = []
                    for index, pos_index in enumerate(pos_index_list):
                        candidate_feature = torch.cat([query_repr, desc_repr], 1)
                        neg_desc_repr = torch.cat([desc_repr[offset_d:], desc_repr[:offset_d]], 0)
                        neg_candidate_feature = torch.cat([query_repr, neg_desc_repr], 1)
                        pos_feature = torch.unsqueeze(candidate_feature[pos_index, ...], dim=0)
                        if index == 0:
                            pred_data = pos_feature
                            pred_data_label = [[1.0]]
                        else:
                            pred_data = torch.cat([pred_data, pos_feature], 0)
                            pred_data_label.append([1.0])
                        # calculate p_\theta(d_k|q,r), neg samples with high score mean that they are hard to distinguish.
                        neg_candidate_list_score = generator.pred_score(neg_candidate_feature[..., 0:512],
                                                                        neg_candidate_feature[..., 512:1024])
                        # softmax for candidate
                        # print(candidate_list_score)
                        neg_candidate_list_score = neg_candidate_list_score.detach().cpu().numpy()
                        exp_rating = np.exp(neg_candidate_list_score - np.max(neg_candidate_list_score))

                        prob = exp_rating / np.sum(exp_rating)
                        # prob = candidate_list_score.detach().cpu().numpy()
                        neg_index = np.random.choice(np.asarray(range(0, len(neg_candidate_feature))), size=[neg_number],
                                                     p=prob.reshape(-1, ))
                        for index in neg_index:
                            neg_feature = torch.unsqueeze(neg_candidate_feature[index, ...], dim=0)
                            pred_data = torch.cat([pred_data, neg_feature], 0)
                            pred_data_label.append([0.0])

                    pred_data_label = torch.cat([torch.tensor(item).to(device) for item in pred_data_label], 0).to(
                        device)

                    input_query = pred_data[..., 0:512]
                    input_des = pred_data[..., 512:1024]

                    loss_d = discriminator(input_query, input_des, pred_data_label) + WEIGHT_DECAY * (
                            criterion(D_w1) + criterion(D_w2)
                            + criterion(D_b1) + criterion(D_b2))

                    optimizer_D.zero_grad()
                    loss_d.backward()
                    optimizer_D.step()
                    optimizer.step()
                    scheduler.step()
                    model.zero_grad()

                    losses_d.append(loss_d.item())

                    num_d += 1
                    if global_step % args.log_every == 0:
                        elapsed = time.time() - itr_start_time
                        logger.info('D -> epoch:[%d/%d] itr:[%d/%d] step_time:%ds Loss=%.5f' %
                                    (d_epoch, D_epoch, global_step % n_iters, n_iters, elapsed,
                                     np.mean(losses_d)))
                        if tb_writer is not None:
                            tb_writer.add_scalar('loss', np.mean(losses_d), global_step)
                        if IS_ON_NSML:
                            summary = {"summary": True, "scope": locals(), "step": global_step}
                            summary.update({'loss': np.mean(losses_d)})
                            nsml.report(**summary)

                        losses_g = []
                        itr_start_time = time.time()
                    global_step = global_step + 1
                    if global_step % args.valid_every == 0:
                        logger.info("\n discriminator testing...")
                        valid_result = validate(valid_set, model, 100000, [1, 5, 10], config['sim_measure'])
                        logger.info(valid_result)
                        if tb_writer is not None:
                            for key, value in valid_result.items():
                                tb_writer.add_scalar(key, value, global_step)
                        if IS_ON_NSML:
                            summary = {"summary": True, "scope": locals(), "step": global_step}
                            summary.update(valid_result)
                            nsml.report(**summary)

                    if global_step % args.save_every == 0:
                        ckpt_path = f'./output/{args.model}/{args.dataset}/{timestamp}/models/step{global_step}.h5'
                        save_model(model, ckpt_path)
                        if IS_ON_NSML:
                            nsml.save(checkpoint=f'model_step{global_step}')

        print('Training generator ......')
        losses_g = []
        G_epoch = 1
        for g_epoch in range(G_epoch):
            num_g = 0
            losses_g = [0.0]

            tbar_g = tqdm(data_loader, desc="training generator " + str(g_epoch) + " epoch")
            for batch in tbar_g:
                tbar_g.set_postfix(loss=np.mean(losses_g))
                tbar_g.update()
                model.train()
                batch_gpu = [tensor.to(device) for tensor in batch]

                query = [tensor.to(device) for tensor in batch[6:8]]
                desc = [tensor.to(device) for tensor in batch[:6]]
                query_repr = model.desc_encoding(*query)
                desc_repr = model.code_encoding(*desc)
                query_repr = F.normalize(query_repr)
                desc_repr = F.normalize(desc_repr)

                # random choose batch_size/sample_frac <q,d> of a batch as positive sample.
                pos_index_list = np.random.choice(np.asarray(range(0, len(query_repr))),
                                                  size=[int(len(query_repr) / sample_frac)])
                neg_sample_number = 1
                all_data_feature = []
                all_data_label = []
                for index, pos_index in enumerate(pos_index_list):
                    candidate_feature = torch.cat([query_repr, desc_repr], 1)
                    neg_desc_repr = torch.cat([desc_repr[offset_g:], desc_repr[:offset_g]], 0)
                    neg_candidate_feature = torch.cat([query_repr, neg_desc_repr], 1)
                    # random choose a negative sample
                    neg_index = np.random.choice(np.asarray(range(0, len(query_repr))), size=[neg_sample_number])

                    pos_feature = torch.unsqueeze(candidate_feature[pos_index, ...], dim=0)

                    if index == 0:
                        all_data_feature = pos_feature
                        all_data_label = [[1.0]]
                    else:
                        all_data_feature = torch.cat([all_data_feature, pos_feature], 0)
                        all_data_label.append([1.0])
                    for index in neg_index:
                        all_data_feature = torch.cat(
                            [all_data_feature, torch.unsqueeze(neg_candidate_feature[index, ...], dim=0)], 0)
                        all_data_label.append([0.0])

                all_list_score = generator.pred_score(all_data_feature[..., 0:512], all_data_feature[..., 512:1024])

                all_list_score = all_list_score.detach().cpu().numpy()
                # softmax for all
                exp_rating = np.exp(all_list_score - np.max(all_list_score))
                prob = exp_rating / np.sum(exp_rating)
                prob_IS = prob * (1.0 - LAMBDA)

                for i in range(len(all_data_feature)):
                    if i % (1 + neg_sample_number) == 0:
                        prob_IS[i] += (LAMBDA / (1.0 * len(all_data_feature) / (1 + neg_sample_number)))

                choose_index = np.random.choice(np.arange(len(all_data_feature)), [int(5 * len(all_data_feature) / 2)],
                                                p=prob_IS.reshape(-1, ))
                choose_feature = []
                for i, index in enumerate(choose_index):
                    if i == 0:
                        choose_feature = torch.unsqueeze(all_data_feature[index, ...], dim=0)
                    else:
                        choose_feature = torch.cat(
                            [choose_feature, torch.unsqueeze(all_data_feature[index, ...], dim=0)], 0)
                choose_IS = np.array(prob)[choose_index] / np.array(prob_IS)[choose_index]
                choose_index = torch.tensor(np.asarray(choose_index)).to(device)
                choose_IS = np.asarray(choose_IS)
                input_query = choose_feature[..., 0:512]
                input_des = choose_feature[..., 512:1024]
                choose_reward = discriminator.get_reward(input_query, input_des)
                choose_reward.detach_()
                loss_g = generator(input_query, input_des, choose_index, choose_reward,
                                   torch.tensor(choose_IS).to(device)) + WEIGHT_DECAY * (
                                 criterion(G_w1) + criterion(G_w2) + criterion(G_b1) + criterion(G_b2))

                optimizer_G.zero_grad()
                loss_g.backward()
                optimizer_G.step()

                losses_g.append(loss_g.item())
                num_g += 1

                if global_step % args.log_every == 0:
                    elapsed = time.time() - itr_start_time
                    logger.info('epo:[%d/%d] itr:[%d/%d] step_time:%ds Loss=%.5f' %
                                (g_epoch, G_epoch, global_step % n_iters, n_iters, elapsed, np.mean(losses_g)))
                    if tb_writer is not None:
                        tb_writer.add_scalar('loss', np.mean(losses_g), global_step)
                    if IS_ON_NSML:
                        summary = {"summary": True, "scope": locals(), "step": global_step}
                        summary.update({'loss': np.mean(losses_g)})
                        nsml.report(**summary)

                    losses_g = []
                    itr_start_time = time.time()
                global_step = global_step + 1



##### Evaluation #####
def validate(valid_set, model, pool_size, K, sim_measure):
    """
    simple validation in a code pool.
    @param: poolsize - size of the code pool, if -1, load the whole test set
            K - the top-K results
    """

    def ACC(real, predict):
        sum = 0.0
        for val in real:
            try:
                index = predict.index(val)
            except ValueError:
                index = -1
            if index != -1: sum = sum + 1
        return sum / float(len(real))

    def MAP(real, predict):
        sum = 0.0
        for id, val in enumerate(real):
            try:
                index = predict.index(val)
            except ValueError:
                index = -1
            if index != -1: sum = sum + (id + 1) / float(index + 1)
        return sum / float(len(real))

    def MRR(real, predict):
        sum = 0.0
        for val in real:
            try:
                index = predict.index(val)
            except ValueError:
                index = -1
            if index != -1: sum = sum + 1.0 / float(index + 1)
        return sum / float(len(real))

    def NDCG(real, predict):
        dcg = 0.0
        idcg = IDCG(len(real))
        for i, predictItem in enumerate(predict):
            if predictItem in real:
                itemRelevance = 1
                rank = i + 1
                dcg += (math.pow(2, itemRelevance) - 1.0) * (math.log(2) / math.log(rank + 1))
        return dcg / float(idcg)

    def IDCG(n):
        idcg = 0
        itemRelevance = 1
        for i in range(n): idcg += (math.pow(2, itemRelevance) - 1.0) * (math.log(2) / math.log(i + 2))
        return idcg

    def RECALL(real, predict, results):
        sum = 0.0
        for val in real:
            try:
                index = predict.index(val)
            except ValueError:
                index = -1
            if index <= results:
                sum += 1
        return sum / float(len(real))

    model.eval()
    device = next(model.parameters()).device

    data_loader = torch.utils.data.DataLoader(dataset=valid_set, batch_size=128,
                                              shuffle=True, drop_last=False, num_workers=1)

    code_reprs, desc_reprs = [], []
    n_processed = 0
    for batch in tqdm(data_loader):
        if len(batch) == 10:  # names, name_len, apis, api_len, toks, tok_len, descs, desc_len, bad_descs, bad_desc_len
            code_batch = [tensor.to(device) for tensor in batch[:6]]
            desc_batch = [tensor.to(device) for tensor in batch[6:8]]
        else:  # code_ids, type_ids, code_mask, good_ids, good_mask, bad_ids, bad_mask
            code_batch = [tensor.to(device) for tensor in batch[:3]]
            desc_batch = [tensor.to(device) for tensor in batch[3:5]]
        with torch.no_grad():
            code_repr = model.code_encoding(*code_batch).data.cpu().numpy().astype(np.float32)
            desc_repr = model.desc_encoding(*desc_batch).data.cpu().numpy().astype(np.float32)  # [poolsize x hid_size]
            if sim_measure == 'cos':
                code_repr = normalize(code_repr)
                desc_repr = normalize(desc_repr)
        code_reprs.append(code_repr)
        desc_reprs.append(desc_repr)
        n_processed += batch[0].size(0)
        # if n_processed > 1280:
        #     break
    code_reprs, desc_reprs = np.vstack(code_reprs), np.vstack(desc_reprs)

    recall_1, accs_1, mrrs_1, maps_1, ndcgs_1 = [], [], [], [], []
    recall_5, accs_5, mrrs_5, maps_5, ndcgs_5 = [], [], [], [], []
    recall_10, accs_10, mrrs_10, maps_10, ndcgs_10 = [], [], [], [], []

    for i in tqdm(range(0, n_processed)):
        desc_vec = np.expand_dims(desc_reprs[i], axis=0)  # [1 x dim]
        if sim_measure == 'cos':
            sims = np.dot(code_reprs, desc_vec.T)[:, 0]  # [the length of test dataset]
        else:
            sims = similarity(code_reprs, desc_vec, sim_measure)  # [the length of test dataset]

        neg_sims = np.negative(sims)
        # predict = np.argpartition(neg_sims, kth=10 - 1)
        predict_origin = np.argsort(neg_sims)
        real = [i]

        for k in K:
            if k == 1:
                predict_1 = predict_origin[:k]
                predict_1 = [int(j) for j in predict_1]
                predict_origin = [int(j) for j in predict_origin]
                recall_1.append(RECALL(real, predict_origin, k))
                accs_1.append(ACC(real, predict_1))
                mrrs_1.append(MRR(real, predict_1))
                maps_1.append(MAP(real, predict_1))
                ndcgs_1.append(NDCG(real, predict_1))
            elif k == 5:
                predict_5 = predict_origin[:k]
                predict_5 = [int(j) for j in predict_5]
                predict_origin = [int(j) for j in predict_origin]
                recall_5.append(RECALL(real, predict_origin, k))
                accs_5.append(ACC(real, predict_5))
                mrrs_5.append(MRR(real, predict_5))
                maps_5.append(MAP(real, predict_5))
                ndcgs_5.append(NDCG(real, predict_5))
            elif k == 10:
                predict_10 = predict_origin[:k]
                predict_10 = [int(j) for j in predict_10]
                predict_origin = [int(j) for j in predict_origin]
                recall_10.append(RECALL(real, predict_origin, k))
                accs_10.append(ACC(real, predict_10))
                mrrs_10.append(MRR(real, predict_10))
                maps_10.append(MAP(real, predict_10))
                ndcgs_10.append(NDCG(real, predict_10))

    return {'recall_1': np.mean(recall_1), 'acc_1': np.mean(accs_1), 'mrr_1': np.mean(mrrs_1), 'map_1': np.mean(maps_1),
            'ndcg_1': np.mean(ndcgs_1),
            'recall_5': np.mean(recall_5), 'acc_5': np.mean(accs_5), 'mrr_5': np.mean(mrrs_5), 'map_5': np.mean(maps_5),
            'ndcg_5': np.mean(ndcgs_5),
            'recall_10': np.mean(recall_10), 'acc_10': np.mean(accs_10), 'mrr_10': np.mean(mrrs_10),
            'map_10': np.mean(maps_10),
            'ndcg_10': np.mean(ndcgs_10)}


def parse_args():
    parser = argparse.ArgumentParser("Train and Validate The Code Search (Embedding) Model")
    parser.add_argument('--data_path', type=str, default='./data/', help='location of the data corpus')
    parser.add_argument('--model', type=str, default='JointEmbeder', help='model name: JointEmbeder, SelfAttnModel')
    parser.add_argument('--dataset', type=str, default='github', help='name of dataset.java, python')
    parser.add_argument('--reload_from', type=int, default=-1, help='epoch to reload from')
    parser.add_argument('--timestamp', type=int, default=-1, help='timestamp model reload from')

    parser.add_argument('-g', '--gpu_id', type=int, default=0, help='GPU ID')
    parser.add_argument('-v', "--visual", action="store_true", default=False,
                        help="Visualize training status in tensorboard")
    parser.add_argument('--automl', action='store_true', default=False, help='use automl')
    # Training Arguments
    parser.add_argument('--log_every', type=int, default=10000, help='interval to log autoencoder training results')
    parser.add_argument('--valid_every', type=int, default=10000, help='interval to validation')
    parser.add_argument('--save_every', type=int, default=100000, help='interval to evaluation to concrete results')
    parser.add_argument('--seed', type=int, default=42, help='random seed')

    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")

    # Model Hyperparameters for automl tuning
    # parser.add_argument('--emb_size', type=int, default=-1, help = 'embedding dim')
    parser.add_argument('--n_hidden', type=int, default=-1,
                        help='number of hidden dimension of code/desc representation')
    parser.add_argument('--lstm_dims', type=int, default=-1)
    parser.add_argument('--margin', type=float, default=-1)
    parser.add_argument('--sim_measure', type=str, default='cos', help='similarity measure for training')

    parser.add_argument('--learning_rate', type=float, help='learning rate')
    # parser.add_argument('--adam_epsilon', type=float)
    # parser.add_argument("--weight_decay", type=float, help="Weight deay if we apply some.")
    # parser.add_argument('--warmup_steps', type=int)

    # reserved args for automl pbt
    parser.add_argument('--pause', default=0, type=int)
    parser.add_argument('--iteration', default=0, type=str)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    torch.backends.cudnn.benchmark = True  # speed up training by using cudnn
    torch.backends.cudnn.deterministic = True  # fix the random seed in cudnn

    train(args)
