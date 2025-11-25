import sys
import torch
import torch.utils.data as data
import torch.nn as nn
import tables
import json
import random
import numpy as np
import pickle
import pandas as pd
from utils import PAD_ID, SOS_ID, EOS_ID, UNK_ID, indexes2sent
from tqdm import tqdm


class CodeSearchDataset(data.Dataset):
    """
    Dataset that has only positive samples.
    """

    def __init__(self, data_dir, f_name, max_name_len, f_api, max_api_len,
                 f_tokens, max_tok_len, f_descs=None, max_desc_len=None):
        self.max_name_len = max_name_len
        self.max_api_len = max_api_len
        self.max_tok_len = max_tok_len
        self.max_desc_len = max_desc_len
        # 1. Initialize file path or list of file names.
        """read training data(list of int arrays) from a hdf5 file"""
        self.training = False
        print("loading data...\n", data_dir + f_name)
        table_name = tables.open_file(data_dir + f_name)
        self.names = table_name.get_node('/phrases')[:].astype(np.long)
        self.idx_names = table_name.get_node('/indices')[:]
        table_api = tables.open_file(data_dir + f_api)
        self.apis = table_api.get_node('/phrases')[:].astype(np.long)
        self.idx_apis = table_api.get_node('/indices')[:]
        table_tokens = tables.open_file(data_dir + f_tokens)
        self.tokens = table_tokens.get_node('/phrases')[:].astype(np.long)
        self.idx_tokens = table_tokens.get_node('/indices')[:]
        if f_descs is not None:
            self.training = True
            table_desc = tables.open_file(data_dir + f_descs)
            self.descs = table_desc.get_node('/phrases')[:].astype(np.long)
            self.idx_descs = table_desc.get_node('/indices')[:]

        assert self.idx_names.shape[0] == self.idx_apis.shape[0]
        assert self.idx_apis.shape[0] == self.idx_tokens.shape[0]
        if f_descs is not None:
            assert self.idx_names.shape[0] == self.idx_descs.shape[0]
        self.data_len = self.idx_names.shape[0]
        print("{} entries".format(self.data_len))

    def pad_seq(self, seq, maxlen):
        if len(seq) < maxlen:
            seq = np.append(seq, [PAD_ID] * (maxlen - len(seq)))
        seq = seq[:maxlen]
        return seq

    def __getitem__(self, offset):
        len, pos = self.idx_names[offset]['length'], self.idx_names[offset]['pos']
        name_len = min(int(len), self.max_name_len)
        name = self.names[pos: pos + name_len]
        name = self.pad_seq(name, self.max_name_len)

        len, pos = self.idx_apis[offset]['length'], self.idx_apis[offset]['pos']
        api_len = min(int(len), self.max_api_len)
        apiseq = self.apis[pos:pos + api_len]
        apiseq = self.pad_seq(apiseq, self.max_api_len)

        len, pos = self.idx_tokens[offset]['length'], self.idx_tokens[offset]['pos']
        tok_len = min(int(len), self.max_tok_len)
        tokens = self.tokens[pos:pos + tok_len]
        tokens = self.pad_seq(tokens, self.max_tok_len)

        if self.training:
            len, pos = self.idx_descs[offset]['length'], self.idx_descs[offset]['pos']
            good_desc_len = min(int(len), self.max_desc_len)
            good_desc = self.descs[pos:pos + good_desc_len]
            good_desc = self.pad_seq(good_desc, self.max_desc_len)

            rand_offset = random.randint(0, self.data_len - 1)
            len, pos = self.idx_descs[rand_offset]['length'], self.idx_descs[rand_offset]['pos']
            bad_desc_len = min(int(len), self.max_desc_len)
            bad_desc = self.descs[pos:pos + bad_desc_len]
            bad_desc = self.pad_seq(bad_desc, self.max_desc_len)

            return name, name_len, apiseq, api_len, tokens, tok_len, good_desc, good_desc_len, bad_desc, bad_desc_len
        return name, name_len, apiseq, api_len, tokens, tok_len

    def __len__(self):
        return self.data_len


def load_dict(filename):
    try:
        return json.loads(open(filename, "r").readline())
    except:
        return pickle.load(open(filename, 'rb'))
    # return pickle.load(open(filename, 'rb'))


def load_vecs(fin):
    """read vectors (2D numpy array) from a hdf5 file"""
    h5f = tables.open_file(fin)
    h5vecs = h5f.root.vecs

    vecs = np.zeros(shape=h5vecs.shape, dtype=h5vecs.dtype)
    vecs[:] = h5vecs[:]
    h5f.close()
    return vecs


def save_vecs(vecs, fout):
    fvec = tables.open_file(fout, 'w')
    atom = tables.Atom.from_dtype(vecs.dtype)
    filters = tables.Filters(complib='blosc', complevel=5)
    ds = fvec.create_carray(fvec.root, 'vecs', atom, vecs.shape, filters=filters)
    ds[:] = vecs
    print('done')
    fvec.close()


if __name__ == '__main__':
    input_dir = './data/github/'
    train_set = CodeSearchDataset(input_dir, 'train.name.h5', 6, 'train.apiseq.h5', 20, 'train.tokens.h5', 30,
                                  'train.desc.h5', 30)
    train_data_loader = torch.utils.data.DataLoader(dataset=train_set, batch_size=1, shuffle=False, num_workers=1)
    from pprint import pprint

    pprint(len(train_data_loader))
    # for i in range(2):
    #     id_1 = 0
    #     id_2 = 0
    #
    #     print('11111111111111')
    #     for index, batch in enumerate(train_data_loader):
    #         name, name_len, apiseq, api_len, tokens, tok_len, good_desc, good_desc_len, bad_desc, bad_desc_len = batch
    #         pprint(batch[-1])
    #         break
    #     print('22222222222222')
    #     for index, batch in enumerate(train_data_loader):
    #         name, name_len, apiseq, api_len, tokens, tok_len, good_desc, good_desc_len, bad_desc, bad_desc_len = batch
    #         pprint(batch[-1])
    #         break
    #     id_1 += 1
    #     print(index)
    #     print(name)
    #     if id_1 == 1:
    #         break
    # print('22222222222222')
    #
    # for index, batch in enumerate(train_data_loader):
    #     name, name_len, apiseq, api_len, tokens, tok_len, good_desc, good_desc_len, bad_desc, bad_desc_len = batch
    #     id_2 += 1
    #     print(index)
    #     print(name)
    #     if id_2 == 1:
    #         break

    # valid_set=CodeSearchDataset(input_dir, 'test.name.h5', 6, 'test.apiseq.h5', 20, 'test.tokens.h5', 30, 'test.desc.h5', 30)
    # valid_data_loader=torch.utils.data.DataLoader(dataset=valid_set, batch_size=1, shuffle=False, num_workers=1)
    # use_set=CodeSearchDataset(input_dir, 'use.name.h5', 6, 'use.apiseq.h5', 20, 'use.tokens.h5', 30)
    # use_data_loader=torch.utils.data.DataLoader(dataset=use_set, batch_size=1, shuffle=False, num_workers=1)
    # vocab_api = load_dict(input_dir+'vocab.apiseq.pkl')
    # vocab_name = load_dict(input_dir+'vocab.name.pkl')
    # vocab_tokens = load_dict(input_dir+'vocab.tokens.pkl')
    # vocab_desc = load_dict(input_dir+'vocab.desc.pkl')

    # print('============ Train Data ================')
    # k=0
    #
    # import pandas as pd
    # import json
    # from pprint import pprint
    # data = pd.DataFrame(columns=["name","name_len", "apiseq", "api_len", "tokens", "tok_len", "good_desc", "good_desc_len", "bad_desc",
    #                              "bad_desc_len"])
    # n = 0
    # with open('./data/train_choose_10000.json', 'a') as f:
    #     for batch in tqdm(train_data_loader):
    #         name, name_len, apiseq, api_len, tokens, tok_len, good_desc, good_desc_len, bad_desc, bad_desc_len = batch
    #         name = name.numpy().tolist()
    #         name_len = name_len.numpy().tolist()
    #         apiseq = apiseq.numpy().tolist()
    #         api_len = api_len.numpy().tolist()
    #         tokens = tokens.numpy().tolist()
    #         tok_len = tok_len.numpy().tolist()
    #         good_desc = good_desc.numpy().tolist()
    #         good_desc_len = good_desc_len.numpy().tolist()
    #         bad_desc = bad_desc.numpy().tolist()
    #         bad_desc_len = bad_desc_len.numpy().tolist()
    #
    #         d = {"name":name,"name_len":name_len, "apiseq":apiseq, "api_len":api_len, "tokens":tokens,
    #              "tok_len":tok_len, "good_desc":good_desc, "good_desc_len":good_desc_len, "bad_desc":bad_desc,
    #                                  "bad_desc_len":bad_desc_len}
    #         json.dump(d,f)
    #         f.write('\n')
    #         n += 1
    #         if n>10000:
    #             break
