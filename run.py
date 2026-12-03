import json
import logging
import os
import numpy as np
import pickle as pk
import datetime
import torch.nn as nn
import torch.optim as optim
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
import time
from utils import AutomaticWeightedLoss
from model import GraphSmile
from sklearn.metrics import confusion_matrix, classification_report, f1_score
from trainer import train_or_eval_model, seed_everything, set_seed, dump_teacher_outputs
from dataloader import (
    IEMOCAPDataset_BERT,
    IEMOCAPDataset_BERT4,
    MELDDataset_BERT,
    CMUMOSEIDataset7,
)
from torch.utils.data import DataLoader
import argparse

parser = argparse.ArgumentParser()

parser.add_argument('--no_cuda',
                    action='store_true',
                    default=False,
                    help='does not use GPU')
parser.add_argument('--gpu', default='2', type=str, help='GPU ids')
parser.add_argument('--port', default='15301', help='MASTER_PORT')
parser.add_argument('--classify', default='emotion', help='sentiment, emotion')
parser.add_argument('--lr',
                    type=float,
                    default=0.00001,
                    metavar='LR',
                    help='learning rate')
parser.add_argument('--l2',
                    type=float,
                    default=0.0001,
                    metavar='L2',
                    help='L2 regularization weight')
parser.add_argument('--batch_size',
                    type=int,
                    default=32,
                    metavar='BS',
                    help='batch size')
parser.add_argument('--epochs',
                    type=int,
                    default=100,
                    metavar='E',
                    help='number of epochs')
parser.add_argument('--tensorboard',
                    action='store_true',
                    default=False,
                    help='Enables tensorboard log')
parser.add_argument(
    '--modals',
    default='tva',
    help='modalities to use: any non-empty subset of t(ext), v(isual), a(coustic); '
    'e.g. tva (full), va (no text), ta (no visual), tv (no acoustic)',
)
parser.add_argument(
    '--dataset',
    default='IEMOCAP',
    help='dataset to train and test.MELD/IEMOCAP/IEMOCAP4/CMUMOSEI7',
)
parser.add_argument(
    '--textf_mode',
    default='textf0',
    help='concat4/concat2/textf0/textf1/textf2/textf3/sum2/sum4',
)

parser.add_argument(
    '--conv_fpo',
    nargs='+',
    type=int,
    default=[3, 1, 1],
    help='n_filter,n_padding; n_out = (n_in + 2*n_padding -n_filter)/stride +1',
)

parser.add_argument('--hidden_dim', type=int, default=256, help='hidden_dim')
parser.add_argument('--no_res', action='store_true', default=False,
                    help='ablation: no residual connection, use last layer only')
parser.add_argument('--no_fcres', action='store_true', default=False,
                    help='ablation: residual connection without the FC layer')
parser.add_argument('--no_seg', action='store_true', default=False,
                    help='ablation: shift samples over all utterance pairs, no segmentation')
parser.add_argument(
    '--win',
    nargs='+',
    type=int,
    default=[17, 17],
    help='[win_p, win_f], -1 denotes all nodes',
)
parser.add_argument('--heter_n_layers',
                    nargs='+',
                    type=int,
                    default=[6, 6, 6],
                    help='heter_n_layers')

parser.add_argument('--drop',
                    type=float,
                    default=0.3,
                    metavar='dropout',
                    help='dropout rate')

parser.add_argument('--shift_win',
                    type=int,
                    default=12,
                    help='windows of sentiment shift')

parser.add_argument(
    '--loss_type',
    default='emo_sen_sft',
    help='auto/epoch/emo_sen_sft/emo_sen/emo_sft/emo/sen_sft/sen',
)
parser.add_argument(
    '--lambd',
    nargs='+',
    type=float,
    default=[1.0, 1.0, 1.0],
    help='[loss_emotion, loss_sentiment, loss_shift]',
)

parser.add_argument('--seed', type=int, default=2024,
                    help='random seed (default 2024, as in the original runs)')
parser.add_argument('--select_on', default='test', choices=['test', 'valid'],
                    help="epoch used for the reported numbers: 'test' = best test emotion F1 "
                    "(original behaviour), 'valid' = best valid_f1_emo, test reported at that epoch")
parser.add_argument('--clean_valid', action='store_true', default=False,
                    help='train on dialogues idx[split:] and validate on idx[:split]; by default the '
                    'repo trains on idx[:n-split], which contains the validation dialogues')
parser.add_argument('--class_weight', action='store_true', default=False,
                    help='weight the emotion NLL loss by inverse class frequency of the train dialogues')
parser.add_argument('--branch_sd', type=float, default=0.0,
                    help='p5 (KD idea A): weight alpha of tau^2*KL(p_H||p_stream) over the six directional streams; 0 = off')
parser.add_argument('--branch_mkl', type=float, default=0.0,
                    help='p5: weight gamma of symmetric KL between the tv/ta/va branch heads; 0 = off')
parser.add_argument('--sd_tau', type=float, default=2.0, help='p5: distillation temperature')
parser.add_argument('--depth_sd', type=float, default=0.0,
                    help='p6 (KD idea B): weight of tau^2*KL(p_H||p_exit) from the full-depth output to shallower exits; 0 = off')
parser.add_argument('--depth_ce', type=float, default=0.0,
                    help='p6: weight of hard-label cross-entropy on the exits (deep supervision); 0 = off')
parser.add_argument('--depth_exits', type=int, nargs='+', default=None,
                    help='p6: which layer counts get an exit head (default: 1..L-1)')
parser.add_argument('--teacher_path', default='',
                    help='p7 (KD idea C): pickle written by --dump_teacher (vid -> sen/emo logits, H)')
parser.add_argument('--sft_soft', type=float, default=0.0,
                    help='p7: blend weight beta of the teacher soft shift target with the hard 0/1 label; 0 = off')
parser.add_argument('--sft_tau', type=float, default=2.0, help='p7: temperature on teacher sentiment logits')
parser.add_argument('--sft_target', default='differ', choices=['differ', 'ordinal'],
                    help='p7: soft shift target, P(sentiments differ) or ordinal distance of expected sentiment')
parser.add_argument('--logit_adj', type=float, default=0.0,
                    help='p9 F: add TAU*log(train class prior) to emotion logits in the training loss only (0 = off)')
parser.add_argument('--rel_kd', type=float, default=0.0,
                    help='p7: weight delta of relational KD (per-dialogue cosine-similarity matrices of H vs teacher); 0 = off')
parser.add_argument('--rel_kd_center', action='store_true',
                    help='p8c: subtract the per-dialogue mean of H (student and teacher) before the cosine')
parser.add_argument('--rel_kd_target', default='teacher', choices=['teacher', 'ones'],
                    help="p8c: rel-KD target matrix; 'ones' = all-ones control (pushes H collinear, no teacher information)")
parser.add_argument('--emo_kd', type=float, default=0.0,
                    help='p10 Step 0: weight W of KD on teacher emotion logits (KL at temperature T, times T^2); 0 = off')
parser.add_argument('--emo_kd_tau', type=float, default=2.0, help='p10: temperature T of the emotion KD')
parser.add_argument('--emo_kd_std', action='store_true', default=False,
                    help='p11: z-score teacher and student emotion logits per utterance before the KD (logit standardization)')
parser.add_argument('--emo_kd_cw', action='store_true', default=False,
                    help='p10 F-KD: weight each utterance KD term by inverse class frequency of its true label '
                         '(N / (K n_c), normalised to mean 1)')
parser.add_argument('--dump_teacher', default='',
                    help='p7: with --select_on valid, save teacher outputs on all train dialogues at the selected epoch')
parser.add_argument('--save_logits', default='',
                    help='p9: save test emotion softmax, labels and utterance ids at the selected epoch (.npz)')
parser.add_argument('--out_json', default='',
                    help='if set, write the selected-epoch result (valid and test, per class) to this file')

parser.add_argument('--graph_free', action='store_true', default=False,
                    help='p10 E: skip the three heterogeneous graph convolutions (same as --heter_n_layers 0 0 0 with no graph built)')

args = parser.parse_args()
if args.graph_free:
    args.heter_n_layers = [0, 0, 0]
set_seed(args.seed)

if args.no_seg:
    args.shift_win = -1  # one window covering the whole dialogue; labels and model agree

if (args.sft_soft > 0 or args.rel_kd > 0) and not args.teacher_path:
    parser.error('--sft_soft/--rel_kd need --teacher_path')
if (args.rel_kd_center or args.rel_kd_target != 'teacher') and args.rel_kd <= 0:
    parser.error('--rel_kd_center/--rel_kd_target need --rel_kd > 0')
if args.rel_kd_center and args.rel_kd_target == 'ones':
    parser.error('--rel_kd_center with --rel_kd_target ones is undefined (centred cosines cannot all be 1)')
if args.emo_kd > 0 and not args.teacher_path:
    parser.error('--emo_kd needs --teacher_path')
if args.emo_kd_cw and args.emo_kd <= 0:
    parser.error('--emo_kd_cw needs --emo_kd > 0')
if args.dump_teacher and args.select_on != 'valid':
    parser.error('--dump_teacher needs --select_on valid (the teacher epoch must not be test-selected)')

if not args.modals or set(args.modals) - set('tva'):
    parser.error("--modals must be a non-empty subset of 't', 'v', 'a'")

os.environ['MASTER_ADDR'] = 'localhost'
os.environ['MASTER_PORT'] = args.port
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
if not torch.cuda.is_available():
    args.no_cuda = True
world_size = max(torch.cuda.device_count(), 1)
os.environ['WORLD_SIZE'] = str(world_size)

MELD_path = ''
IEMOCAP_path = ''
IEMOCAP4_path = ''
CMUMOSEI7_path = ''

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def init_ddp(local_rank):
    try:
        if not dist.is_initialized():
            backend = 'gloo' if args.no_cuda else 'nccl'
            if not args.no_cuda:
                torch.cuda.set_device(local_rank)
            os.environ['RANK'] = str(local_rank)
            dist.init_process_group(backend=backend, init_method='env://')
        else:
            logger.info('Distributed process group already initialized.')
    except Exception as e:
        logger.error(f'Failed to initialize distributed process group: {e}')
        raise


def reduce_tensor(tensor: torch.Tensor):
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= dist.get_world_size()

    return rt


def get_ddp_generator(seed=3407):
    local_rank = dist.get_rank()
    g = torch.Generator()
    g.manual_seed(seed + local_rank)

    return g


class _IndexSampler(DistributedSampler):
    # DistributedSampler yields positions in the list it was given; map them back to dataset indices.

    def __init__(self, idx):
        super().__init__(idx)
        self.idx = idx

    def __iter__(self):
        return iter([self.idx[i] for i in super().__iter__()])


def get_train_valid_sampler(trainset, valid_ratio):
    size = len(trainset)
    idx = list(range(size))
    split = int(valid_ratio * size)

    if args.clean_valid:
        return _IndexSampler(idx[split:]), _IndexSampler(idx[:split])
    return DistributedSampler(idx[split:]), DistributedSampler(idx[:split])


def get_data_loaders(path, dataset_class, batch_size, valid_ratio, num_workers,
                     pin_memory):

    trainset = dataset_class(path)
    train_sampler, valid_sampler = get_train_valid_sampler(
        trainset, valid_ratio)
    train_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        sampler=train_sampler,
        collate_fn=trainset.collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    valid_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        sampler=valid_sampler,
        collate_fn=trainset.collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    tr_idx, va_idx = set(train_sampler), set(valid_sampler)
    print('split: {} train dialogues, {} valid dialogues, {} valid dialogues also in train '
          '(clean_valid={})'.format(len(tr_idx), len(va_idx), len(tr_idx & va_idx), args.clean_valid))
    testset = dataset_class(path, train=False)
    test_loader = DataLoader(
        testset,
        batch_size=batch_size,
        collate_fn=testset.collate_fn,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, valid_loader, test_loader


def setup_samplers(trainset, valid_ratio, epoch):
    train_sampler, valid_sampler = get_train_valid_sampler(
        trainset, valid_ratio=valid_ratio)
    train_sampler.set_epoch(epoch)
    valid_sampler.set_epoch(epoch)


def main(local_rank):
    print(f'Running main(**args) on rank {local_rank}.')
    init_ddp(local_rank)  # 初始化

    today = datetime.datetime.now()
    name_ = args.modals + '_' + args.dataset

    cuda = torch.cuda.is_available() and not args.no_cuda
    if args.tensorboard:
        from tensorboardX import SummaryWriter

        writer = SummaryWriter()

    n_epochs = args.epochs
    batch_size = args.batch_size
    modals = args.modals

    if args.dataset == 'IEMOCAP':
        embedding_dims = [1024, 342, 1582]
    elif args.dataset == 'IEMOCAP4':
        embedding_dims = [1024, 512, 100]
    elif args.dataset == 'MELD':
        embedding_dims = [1024, 342, 300]
    elif args.dataset == 'CMUMOSEI7':
        embedding_dims = [1024, 35, 384]

    if args.dataset == 'MELD' or args.dataset == 'CMUMOSEI7':
        n_classes_emo = 7
    elif args.dataset == 'IEMOCAP':
        n_classes_emo = 6
    elif args.dataset == 'IEMOCAP4':
        n_classes_emo = 4

    seed_everything()
    model = GraphSmile(args, embedding_dims, n_classes_emo)

    print('trainable parameters: {}'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)))
    device = torch.device('cuda', local_rank) if cuda else torch.device('cpu')
    model = model.to(device)
    model = DDP(
        model,
        device_ids=[local_rank] if cuda else None,
        output_device=local_rank if cuda else None,
        find_unused_parameters=True,
    )

    loss_function_emo = nn.NLLLoss()
    loss_function_sen = nn.NLLLoss()
    loss_function_shift = nn.NLLLoss()

    if args.loss_type == 'auto_loss':
        awl = AutomaticWeightedLoss(3)
        optimizer = optim.AdamW(
            [
                {
                    'params': model.parameters()
                },
                {
                    'params': awl.parameters(),
                    'weight_decay': 0
                },
            ],
            lr=args.lr,
            weight_decay=args.l2,
            amsgrad=True,
        )
    else:
        optimizer = optim.AdamW(model.parameters(),
                                lr=args.lr,
                                weight_decay=args.l2,
                                amsgrad=True)

    if args.dataset == 'MELD':
        train_loader, valid_loader, test_loader = get_data_loaders(
            path=MELD_path,
            dataset_class=MELDDataset_BERT,
            valid_ratio=0.1,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=False,
        )
    elif args.dataset == 'IEMOCAP':
        train_loader, valid_loader, test_loader = get_data_loaders(
            path=IEMOCAP_path,
            dataset_class=IEMOCAPDataset_BERT,
            valid_ratio=0.1,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=False,
        )
    elif args.dataset == 'IEMOCAP4':
        train_loader, valid_loader, test_loader = get_data_loaders(
            path=IEMOCAP4_path,
            dataset_class=IEMOCAPDataset_BERT4,
            valid_ratio=0.1,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=False,
        )
    elif args.dataset == 'CMUMOSEI7':
        train_loader, valid_loader, test_loader = get_data_loaders(
            path=CMUMOSEI7_path,
            dataset_class=CMUMOSEIDataset7,
            valid_ratio=0.1,
            batch_size=batch_size,
            num_workers=0,
            pin_memory=False,
        )
    else:
        print('There is no such dataset')

    if args.class_weight:
        # Same dialogues the train loader draws (see get_train_valid_sampler).
        ds = train_loader.dataset
        train_idx = sorted(set(train_loader.sampler))
        counts = np.bincount(
            np.concatenate([np.asarray(ds.labels_emotion[ds.keys[i]]) for i in train_idx]),
            minlength=n_classes_emo).astype(np.float64)
        weights = counts.sum() / (n_classes_emo * counts)  # N / (K * n_c)
        print('class_weight: counts {}, weights {}'.format(
            counts.astype(int).tolist(), np.round(weights, 3).tolist()))
        loss_function_emo = nn.NLLLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device))

    kd = {'depth_ce': args.depth_ce, 'sft_soft': args.sft_soft, 'sft_tau': args.sft_tau,
          'sft_target': args.sft_target, 'rel_kd': args.rel_kd,
          'rel_kd_center': args.rel_kd_center, 'rel_kd_target': args.rel_kd_target}
    if args.logit_adj > 0:
        ds = train_loader.dataset
        train_idx = sorted(set(train_loader.sampler))
        counts = np.bincount(
            np.concatenate([np.asarray(ds.labels_emotion[ds.keys[i]]) for i in train_idx]),
            minlength=n_classes_emo).astype(np.float64)
        prior = counts / counts.sum()
        kd['logit_adj_shift'] = torch.tensor(args.logit_adj * np.log(prior), dtype=torch.float32)
        print('logit_adj: tau {}, counts {}, shift {}'.format(
            args.logit_adj, counts.astype(int).tolist(), np.round(kd['logit_adj_shift'].numpy(), 3).tolist()))
    if args.emo_kd > 0:
        kd['emo_kd'], kd['emo_kd_tau'] = args.emo_kd, args.emo_kd_tau
        kd['emo_kd_std'] = args.emo_kd_std
        if args.emo_kd_cw:
            ds = train_loader.dataset
            train_idx = sorted(set(train_loader.sampler))
            counts = np.bincount(
                np.concatenate([np.asarray(ds.labels_emotion[ds.keys[i]]) for i in train_idx]),
                minlength=n_classes_emo).astype(np.float64)
            w = counts.sum() / (n_classes_emo * counts)  # N / (K * n_c), as --class_weight
            w = w / w.mean()
            kd['emo_kd_w'] = torch.tensor(w, dtype=torch.float32)
            print('emo_kd_cw: counts {}, weights (mean 1) {}'.format(
                counts.astype(int).tolist(), np.round(w, 3).tolist()))
        print('emo_kd: W {}, tau {}, cw {}'.format(args.emo_kd, args.emo_kd_tau, args.emo_kd_cw))
    if args.teacher_path:
        with open(args.teacher_path, 'rb') as f:
            kd['teacher'] = pk.load(f)
        missing = set(train_loader.dataset.keys) - set(kd['teacher'])
        if missing:
            raise ValueError(f'teacher lacks {len(missing)} train dialogues')
        print(f'teacher: {args.teacher_path} ({len(kd["teacher"])} dialogues)')
    teacher_dump = None

    best_f1_emo, best_f1_sen, best_loss = None, None, None
    best_label_emo, best_pred_emo = None, None
    best_label_sen, best_pred_sen = None, None
    best_extracted_feats = None
    all_f1_emo, all_acc_emo, all_loss = [], [], []
    all_f1_sen, all_acc_sen = [], []
    sel = None  # result at the epoch chosen by --select_on valid
    best_keep = None  # p9 --save_logits: test softmax at the selected epoch
    all_f1_sft, all_acc_sft = [], []

    for epoch in range(n_epochs):
        if args.dataset == 'MELD':
            trainset = MELDDataset_BERT(MELD_path)
        elif args.dataset == 'IEMOCAP':
            trainset = IEMOCAPDataset_BERT(IEMOCAP_path)
        elif args.dataset == 'IEMOCAP4':
            trainset = IEMOCAPDataset_BERT4(IEMOCAP4_path)
        elif args.dataset == 'CMUMOSEI7':
            trainset = CMUMOSEIDataset7(CMUMOSEI7_path)

        setup_samplers(trainset, valid_ratio=0.1, epoch=epoch)

        start_time = time.time()

        train_loss, _, _, train_acc_emo, train_f1_emo, _, _, train_acc_sen, train_f1_sen, train_acc_sft, train_f1_sft, _, _, _ = train_or_eval_model(
            model,
            loss_function_emo,
            loss_function_sen,
            loss_function_shift,
            train_loader,
            epoch,
            cuda,
            args.modals,
            optimizer,
            True,
            args.dataset,
            args.loss_type,
            args.lambd,
            args.epochs,
            args.classify,
            args.shift_win,
            kd=kd,
        )

        valid_loss, valid_label_emo, valid_pred_emo, valid_acc_emo, valid_f1_emo, _, _, valid_acc_sen, valid_f1_sen, valid_acc_sft, valid_f1_sft, _, _, _ = train_or_eval_model(
            model,
            loss_function_emo,
            loss_function_sen,
            loss_function_shift,
            valid_loader,
            epoch,
            cuda,
            args.modals,
            None,
            False,
            args.dataset,
            args.loss_type,
            args.lambd,
            args.epochs,
            args.classify,
            args.shift_win,
            kd=kd,
        )

        print(
            'epoch: {}, train_loss: {}, train_acc_emo: {}, train_f1_emo: {}, valid_loss: {}, valid_acc_emo: {}, valid_f1_emo: {}'
            .format(
                epoch + 1,
                train_loss,
                train_acc_emo,
                train_f1_emo,
                valid_loss,
                valid_acc_emo,
                valid_f1_emo,
            ))

        if local_rank == 0:
            test_stats = {}
            test_keep = {} if args.save_logits else None
            test_loss, test_label_emo, test_pred_emo, test_acc_emo, test_f1_emo, test_label_sen, test_pred_sen, test_acc_sen, test_f1_sen, test_acc_sft, test_f1_sft, _, test_initial_feats, test_extracted_feats = train_or_eval_model(
                model,
                loss_function_emo,
                loss_function_sen,
                loss_function_shift,
                test_loader,
                epoch,
                cuda,
                args.modals,
                None,
                False,
                args.dataset,
                args.loss_type,
                args.lambd,
                args.epochs,
                args.classify,
                args.shift_win,
                kd=kd,
                stats=test_stats,
                keep=test_keep,
            )

            all_f1_emo.append(test_f1_emo)
            all_acc_emo.append(test_acc_emo)
            all_f1_sft.append(test_f1_sft)
            all_acc_sft.append(test_acc_sft)

            print(
                'test_loss: {}, test_acc_emo: {}, test_f1_emo: {}, test_acc_sen: {}, test_f1_sen: {}, test_acc_sft: {}, test_f1_sft: {}, total time: {} sec, {}'
                .format(
                    test_loss,
                    test_acc_emo,
                    test_f1_emo,
                    test_acc_sen,
                    test_f1_sen,
                    test_acc_sft,
                    test_f1_sft,
                    round(time.time() - start_time, 2),
                    time.strftime('%Y-%m-%d %H:%M:%S',
                                  time.localtime(time.time())),
                ))
            if test_stats:
                print('test exits (layers {}): wf1 {} acc {}'.format(
                    model.module.depth_exits, test_stats['exit_f1'], test_stats['exit_acc']))
            print('-' * 100)

            if args.select_on == 'valid':
                if sel is None or sel['valid_f1_emo'] < valid_f1_emo:
                    sel = {
                        'epoch': epoch + 1,
                        'valid_f1_emo': valid_f1_emo,
                        'valid_acc_emo': valid_acc_emo,
                        'valid_per_class_f1': f1_score(
                            valid_label_emo, valid_pred_emo, average=None,
                            labels=list(range(n_classes_emo)), zero_division=0).tolist(),
                        'test_acc_emo': test_acc_emo,
                        'test_f1_emo': test_f1_emo,
                        'test_per_class_f1': f1_score(
                            test_label_emo, test_pred_emo, average=None,
                            labels=list(range(n_classes_emo)), zero_division=0).tolist(),
                        'test_confusion': confusion_matrix(
                            test_label_emo, test_pred_emo,
                            labels=list(range(n_classes_emo))).tolist(),
                        **({'test_exit_f1': test_stats['exit_f1'],
                            'test_exit_acc': test_stats['exit_acc'],
                            'exits': model.module.depth_exits} if test_stats else {}),
                    }
                    if args.dump_teacher:
                        teacher_dump = dump_teacher_outputs(
                            model, train_loader.dataset, batch_size, cuda)
                    best_f1_emo = test_f1_emo
                    best_f1_sen = test_f1_sen
                    best_label_emo, best_pred_emo = test_label_emo, test_pred_emo
                    best_keep = test_keep
                    best_label_sen, best_pred_sen = test_label_sen, test_pred_sen
            elif args.classify == 'emotion':
                if best_f1_emo == None or best_f1_emo < test_f1_emo:
                    best_f1_emo = test_f1_emo
                    best_f1_sen = test_f1_sen
                    best_label_emo, best_pred_emo = test_label_emo, test_pred_emo
                    best_keep = test_keep
                    best_label_sen, best_pred_sen = test_label_sen, test_pred_sen

            elif args.classify == 'sentiment':
                if best_f1_sen == None or best_f1_sen < test_f1_sen:
                    best_f1_emo = test_f1_emo
                    best_f1_sen = test_f1_sen
                    best_label_emo, best_pred_emo = test_label_emo, test_pred_emo
                    best_keep = test_keep
                    best_label_sen, best_pred_sen = test_label_sen, test_pred_sen

            if (epoch + 1) % 10 == 0:
                np.set_printoptions(suppress=True)
                print(
                    classification_report(best_label_emo,
                                          best_pred_emo,
                                          digits=4,
                                          zero_division=0))
                print(confusion_matrix(best_label_emo, best_pred_emo))
                print(
                    classification_report(best_label_sen,
                                          best_pred_sen,
                                          digits=4,
                                          zero_division=0))
                print(confusion_matrix(best_label_sen, best_pred_sen))
                print('-' * 100)

        dist.barrier()

        if args.tensorboard:
            writer.add_scalar("test: accuracy", test_acc_emo, epoch)
            writer.add_scalar("test: fscore", test_f1_emo, epoch)
            writer.add_scalar("train: accuracy", train_acc_emo, epoch)
            writer.add_scalar("train: fscore", train_f1_emo, epoch)

        if cuda and epoch == 1:
            allocated_memory = torch.cuda.memory_allocated()
            reserved_memory = torch.cuda.memory_reserved()
            print(f"Allocated Memory: {allocated_memory / 1024**2:.2f} MB")
            print(f"Reserved Memory: {reserved_memory / 1024**2:.2f} MB")
            print(
                f"All Memory: {(allocated_memory + reserved_memory) / 1024**2:.2f} MB"
            )

    if args.tensorboard:
        writer.close()
    if local_rank == 0:
        print("Test performance..")
        if sel is not None:
            print("Selected on valid_f1_emo, epoch {}: valid_f1_emo {}, "
                  "Acc: {}, F-Score: {}".format(sel['epoch'], sel['valid_f1_emo'],
                                                sel['test_acc_emo'], sel['test_f1_emo']))
            sel['seed'] = args.seed
            print('RESULT_JSON ' + json.dumps(sel))
            if args.out_json:
                with open(args.out_json, 'w') as f:
                    json.dump(sel, f)
        else:
            print("Acc: {}, F-Score: {}".format(max(all_acc_emo), max(all_f1_emo)))
            if args.out_json:
                # paper protocol (test-selected): max over epochs, as the original code reports
                i = int(np.argmax(all_f1_emo))
                with open(args.out_json, 'w') as f:
                    json.dump({'protocol': 'paper', 'seed': args.seed,
                               'test_f1_emo': max(all_f1_emo), 'test_acc_emo': max(all_acc_emo),
                               'epoch_best_f1': i + 1, 'test_acc_at_best_f1': all_acc_emo[i],
                               'test_per_class_f1': f1_score(
                                   best_label_emo, best_pred_emo, average=None,
                                   labels=list(range(n_classes_emo)), zero_division=0).tolist()}, f)
        if args.save_logits and best_keep is not None:
            os.makedirs(os.path.dirname(args.save_logits) or '.', exist_ok=True)
            np.savez(args.save_logits, prob=best_keep['prob'].astype(np.float32),
                     label=best_keep['label'], uid=best_keep['uid'])
            print(f'saved logits: {args.save_logits} ({len(best_keep["uid"])} utterances)')
        if teacher_dump is not None:
            os.makedirs(os.path.dirname(args.dump_teacher) or '.', exist_ok=True)
            with open(args.dump_teacher, 'wb') as f:
                pk.dump(teacher_dump, f)
            print(f'teacher dump: {args.dump_teacher} ({len(teacher_dump)} dialogues, epoch {sel["epoch"]})')
        os.makedirs('results', exist_ok=True)
        if not os.path.exists("results/record_{}_{}_{}.pk".format(
                today.year, today.month, today.day)):
            with open(
                    "results/record_{}_{}_{}.pk".format(
                        today.year, today.month, today.day),
                    "wb",
            ) as f:
                pk.dump({}, f)
        with open(
                "results/record_{}_{}_{}.pk".format(today.year, today.month,
                                                    today.day),
                "rb",
        ) as f:
            record = pk.load(f)
        key_ = name_
        if record.get(key_, False):
            record[key_].append(max(all_f1_emo))
        else:
            record[key_] = [max(all_f1_emo)]
        if record.get(key_ + "record", False):
            record[key_ + "record"].append(
                classification_report(best_label_emo,
                                      best_pred_emo,
                                      digits=4,
                                      zero_division=0))
        else:
            record[key_ + "record"] = [
                classification_report(best_label_emo,
                                      best_pred_emo,
                                      digits=4,
                                      zero_division=0)
            ]
        with open(
                "results/record_{}_{}_{}.pk".format(today.year, today.month,
                                                    today.day),
                "wb",
        ) as f:
            pk.dump(record, f)

        print(
            classification_report(best_label_emo,
                                  best_pred_emo,
                                  digits=4,
                                  zero_division=0))
        print(confusion_matrix(best_label_emo, best_pred_emo))
        print(
            classification_report(best_label_sen,
                                  best_pred_sen,
                                  digits=4,
                                  zero_division=0))
        print(confusion_matrix(best_label_sen, best_pred_sen))

    dist.destroy_process_group()


if __name__ == "__main__":
    print(args)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("not args.no_cuda:", not args.no_cuda)
    n_gpus = torch.cuda.device_count()
    print(f"Use {n_gpus} GPUs")
    if n_gpus == 0:
        main(0)
    else:
        mp.spawn(fn=main, args=(), nprocs=n_gpus)
