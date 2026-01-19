import argparse
import pickle
import os
import numpy as np

from collections import defaultdict

DATA_PATH = 'data/'


parser = argparse.ArgumentParser(
    description="pre_process"
)
parser.add_argument(
    '--dataset', type=str,
    help="Dataset name"
)
parser.add_argument(
    '--init', default=False, action='store_true',
    help='init'
)

args = parser.parse_args()


def data_init():
    files = ['train', 'valid', 'test']
    data = {}
    for f in files:
        data[f] = []
        with open(os.path.join(DATA_PATH, f + 'ids.txt'), 'r') as fr:
            for line in fr.readlines():
                line_split = line.strip().split('\t')
                data[f].append([int(i) for i in line_split[:4]])
            fr.close()

        with open(os.path.join(DATA_PATH, f + '.pickle'), 'wb') as out:
            pickle.dump(np.array(data[f]).astype('uint64'), out)
            out.close()

    # create filtering files
    with open(os.path.join(DATA_PATH, 'stat.txt'), 'r') as fr:
        line = fr.readline()
        line_split = line.split()
        n_relations = int(line_split[1])
        fr.close()
    to_skip = {'lhs': defaultdict(set), 'rhs': defaultdict(set)}
    for f in files:
        examples = pickle.load(open(os.path.join(DATA_PATH, f + '.pickle'), 'rb'))
        for lhs, rel, rhs, ts in examples:
            to_skip['lhs'][(rhs, rel + n_relations, ts)].add(lhs)  # reciprocals
            to_skip['rhs'][(lhs, rel, ts)].add(rhs)

    to_skip_final = {'lhs': {}, 'rhs': {}}
    for kk, skip in to_skip.items():
        for k, v in skip.items():
            to_skip_final[kk][k] = sorted(list(v))

    out = open(os.path.join(DATA_PATH, 'to_skip.pickle'), 'wb')
    pickle.dump(to_skip_final, out)
    out.close()


def process_iteration():
    found_data = []
    found_file = os.path.join(DATA_PATH, 'foundids.txt')
    if os.path.exists(found_file):
        with open(found_file, 'r') as fr:
            for line in fr.readlines():
                if len(line.strip()) == 0:
                    continue
                line_split = line.strip().split('\t')
                found_data.append([int(i) for i in line_split[:4]])
            fr.close()

    train_file = os.path.join(DATA_PATH, 'trainids.txt')
    train_data = []
    with open(train_file, 'r') as fr:
        for line in fr.readlines():
            line_split = line.strip().split('\t')
            train_data.append([int(i) for i in line_split])
        fr.close()
    if len(found_data) > 0:
        train_data += found_data

    train_file_pickle = os.path.join(DATA_PATH, 'train.pickle')
    with open(train_file_pickle, 'wb') as out:
        pickle.dump(np.array(train_data).astype('uint64'), out)
        out.close()

    infer_file = os.path.join(DATA_PATH, 'inferids.txt')
    infer_file_pickle = os.path.join(DATA_PATH, 'infer.pickle')
    if os.path.exists(infer_file):
        infer_data = []
        with open(infer_file, 'r') as fr:
            for line in fr.readlines():
                line_split = line.strip().split('\t')
                infer_data.append([int(i) for i in line_split])
            fr.close()

        with open(infer_file_pickle, 'wb') as out:
            pickle.dump(np.array(infer_data).astype('uint64'), out)
            out.close()


if __name__ == "__main__":
    DATA_PATH = os.path.join(DATA_PATH, args.dataset)
    if args.init:
        data_init()
    else:
        process_iteration()
