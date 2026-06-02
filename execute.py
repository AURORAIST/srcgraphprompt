from unittest import loader
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import f1_score
import random

from models import LogReg
from preprompt import PrePrompt, pca_compression
import preprompt
import pdb
import os
import sys
import tqdm
import argparse
import time
from downprompt import downprompt, downprompt_graph
import csv
from tqdm import tqdm

# ------------------------------------------------------------
# 本脚本是 SAMGPT 的主入口：
# 1) 从多个预训练数据集上进行预训练（或加载已有 checkpoint）
# 2) 在指定下游数据集上做 few-shot（node 或 graph）分类评测
#
# 主要流程：
# - 解析参数
# - 准备预训练数据（必要时做缓存：feature/adj/aug/...）
# - 训练 PrePrompt 模型（或 skip_pretrain=1 时直接 load）
# - 计算下游数据集 embedding
# - 对每个 shotnum、每个 split(i=0..99) 训练一个 downprompt 分类头并评测
# ------------------------------------------------------------

parser = argparse.ArgumentParser("SAMGPT")
import torch.nn.functional as F
import torch
import logging

# Ensure logs/prints show up promptly when running under nohup (stdout is block-buffered).
# 在某些环境（如 nohup）stdout 默认块缓冲，reconfigure(line_buffering=True) 可提升日志实时性。
try:
    import sys

    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# --- PyTorch 2.6+ compatibility: torch.load defaults weights_only=True ---
# PyTorch 2.6+ 中 torch.load 默认 weights_only=True。
# 但本项目缓存文件中可能包含 scipy.sparse.csr_matrix 等对象，
# 在 weights_only=True 时会被阻止反序列化导致 UnpicklingError。
# 这里显式对“本地可信文件”使用 weights_only=False。


def torch_load_trusted(path: str, map_location=None):
    """用于加载本地可信缓存/检查点（允许 pickle 任意对象）。"""
    return torch.load(path, map_location=map_location, weights_only=False)


# Convenience helper for state_dict checkpoints.
def load_state_dict_trusted(path: str, map_location=None):
    """加载 state_dict，并做基本类型检查。"""
    sd = torch_load_trusted(path, map_location=map_location)
    if not isinstance(sd, dict):
        raise TypeError(f"Expected a state_dict (dict) in {path}, got {type(sd)}")
    return sd


torch.cuda.empty_cache()

# ------------------- 命令行参数 -------------------

# ========== 数据与输入（Dataset / I/O） ==========
# --dataset: 下游评估使用的数据集名称（如 Cora）
parser.add_argument('--dataset', type=str, default="Cora", help='data')
# --pretrain_datasets: 用于预训练的多个数据集（可用于跨域负例构造）
parser.add_argument(
    '--pretrain_datasets',
    nargs='+',
    type=str,
    help='pretrain datasets',
    default=['Citeseer', 'Pubmed', 'Photo', 'Computers', 'FacebookPagePage', 'LastFMAsia'],
)
# --downstream_task: 下游任务类型，node 或 graph（控制下游头/评估流程）
parser.add_argument('--downstream_task', type=str, default='node', help='node or graph')
# --graphId: 针对多图数据集，选择预训练时要使用的图 id 列表
parser.add_argument('--graphId', nargs='+', type=int, default=[1], help="target graph's id in one dataset")

# ========== 预训练与采样（Pretrain / Aug / Sampling） ==========
# --pretrain_method: 选择预训练方法：GRAPHCL（对比） / LP（负采样） / splitLP
parser.add_argument('--pretrain_method', type=str, default="GRAPHCL", help='GRAPHCL or LP or splitLP')
# --aug_type: 增强类型（edge/mask），影响构造增强视图的方式
parser.add_argument('--aug_type', type=str, default="edge", help='aug type: mask or edge')
# --drop_percent: 用于 edge/mask 增强的丢弃比例
parser.add_argument('--drop_percent', type=float, default=0.1, help='drop percent')
# --skip_pretrain: 若为 1 则尝试加载已有 checkpoint（跳过预训练）
parser.add_argument('--skip_pretrain', type=int, default=1, help='try to use trained models')

# ========== 通用/全局参数（General） ==========
# 以下为通用/全局超参，适用于所有预训练方法：模型结构、融合方式、隐藏维度等
# ========== 模型结构与 Prompt（Model / Prompt） ==========
# --combinetype: 文本/特征融合类型（如 mul/add），影响 prompt 与特征如何组合
parser.add_argument('--combinetype', type=str, default='mul', help='the type of text combining')
# --alpha / --beta: 融合权重系数（结合 downprompt/PrePrompt 设计影响最终融合）
parser.add_argument('--alpha', type=float, default=1.0, help='alpha of combines')
parser.add_argument('--beta', type=float, default=1.0, help='beta of combines')
# --unify_dim: PCA/压缩后特征维度（统一编码维度）
parser.add_argument('--unify_dim', type=int, default=50, help='unify_dim')
# --hid_units / --layers_num / --backbone: 编码器隐藏维度、层数与骨架（gcn 等）
parser.add_argument('--hid_units', type=int, default=256, help='hid_units')
parser.add_argument('--layers_num', type=int, default=3, help='layers_num')
parser.add_argument('--backbone', type=str, default='gcn', help='backbone')

# ========== 训练/优化（Training / Optimization） ==========
# --seed: 随机种子（用于可复现性）
parser.add_argument('--seed', type=int, default=39, help='seed')
# --shot_num: few-shot 中的 shot 数
parser.add_argument('--shot_num', type=int, default=1, help='shot_num')
# --lr: 预训练或下游训练的学习率（全局默认）
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')

# ========== GRAPHCL 专用参数 ==========
# 以下参数仅在 pretrain_method==GRAPHCL 时生效，控制 node/graph 对比及可靠性加权相关行为
# --graphcl_mode: GRAPHCL 的具体模式（原始 node-level 或 cross-domain node-graph / proto）
parser.add_argument('--graphcl_mode', type=str, default='original', choices=['original', 'cross_domain_node_graph', 'graph_proto', 'cross_domain_graph', 'cross_domain', 'domain_proto'], help='GRAPHCL training mode: original node-level corruption, cross-domain node-graph contrast, or graph-level prototype contrast')
# --reliability_loss: 是否启用基于 PDF 的可靠性加权（影响 GRAPHCL 加权方案）
parser.add_argument('--reliability_loss', type=int, default=1, help='use PDF reliability-weighted GRAPHCL loss')
# --graphcl_temperature: InfoNCE 中的温度缩放（影响正负对比的平滑度）
parser.add_argument('--graphcl_temperature', type=float, default=0.2, help='temperature for graphcl/infoNCE losses')
# --reliability_mode: 可靠性来源（embedding/desriptor）
parser.add_argument(
    '--reliability_mode',
    type=str,
    default='embedding_descriptor',
    choices=['embedding', 'descriptor', 'embedding_descriptor'],
    help='reliability source',
)
# 可视化/日志相关：可靠性直方图保存/记录的控制项
parser.add_argument('--reliability_visualize', type=int, default=1, help='save reliability histogram images')
parser.add_argument('--reliability_visual_interval', type=int, default=1000000, help='save reliability histogram every N forwards')
parser.add_argument('--reliability_log_interval', type=int, default=1000, help='log reliability stats every N forwards')
parser.add_argument('--reliability_objective', type=str, default='bce', choices=['bce', 'pdf_infonce', 'dgi_compat'], help='weighted contrastive objective')

# ========== LP / splitLP 专用参数 ==========
# 以下参数仅在 pretrain_method==LP 或 splitLP 时生效，控制负采样与 LP 损失行为
# --lp_temp: LP/compareloss 的温度（距离/相似度缩放）
parser.add_argument('--lp_temp', type=float, default=1.0, help='temperature for LP/compareloss')
# --negative_samples_num: LP 负采样时每个节点/图的负例数
parser.add_argument('--negative_samples_num', type=int, default=40, help='negative_samples_num')

# ========== 日志/运行/兼容性（Logging / Runtime / Misc） ==========
# --gpu: 指定使用的 GPU id
parser.add_argument('--gpu', type=int, default=0, help='gpu')
# --log_epoch_interval: 训练时每 N 个 epoch 打印一次日志
parser.add_argument('--log_epoch_interval', type=int, default=10, help='print training logs every N epochs')
# --concat_struct_after_encode: 旧兼容标志，控制是否在编码后拼接结构描述符
parser.add_argument('--concat_struct_after_encode', type=int, default=0, help='legacy flag; downstream descriptor concat is disabled')

parser.add_argument('--ablation_pre', type=str, default='all', help='ablation_pre')
parser.add_argument('--ablation_down', type=str, default='all', help='ablation_down')

args = parser.parse_args()

mode_alias = {
    'cross_domain_graph': 'cross_domain_node_graph',
    'cross_domain': 'cross_domain_node_graph',
    'domain_proto': 'graph_proto',
}
args.graphcl_mode = mode_alias.get(args.graphcl_mode, args.graphcl_mode)

import warnings

warnings.filterwarnings("ignore")
print('-' * 100)
print(args)
print('-' * 100)

# ------------------- 参数展开/别名 -------------------
shot_num = args.shot_num
pretrain_dataset_names = args.pretrain_datasets
aug_type = args.aug_type
drop_percent = args.drop_percent

# 用于命名实验/文件
pretrain_dataset_str = ''
for strs in pretrain_dataset_names:
    pretrain_dataset_str += '_' + strs

import os

print(os.getpid())
print("CUDA Available:", torch.cuda.is_available())
print('gpu:', str(args.gpu))
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# 直接指定单卡 id（注意：如果用多进程/多卡 launcher，需要额外处理）
torch.cuda.set_device(args.gpu)

# ------------------- 随机种子 -------------------
seed = args.seed
random.seed(seed)
np.random.seed(seed)

import torch
import torch.nn as nn

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

# 路径准备：
# parent_directory := 项目根（src 的上一级）
current_file_path = os.path.abspath(__file__)
parent_directory = os.path.dirname(os.path.dirname(current_file_path))
sys.path.append(parent_directory)
current_dir = os.path.dirname(current_file_path)

from torch_geometric.loader import DataLoader
from utils.dataset import *
from utils import process
from utils import aug
from torch.cuda.amp import autocast, GradScaler

# ------------------- 训练/模型超参 -------------------
nb_epochs = 10000
patience = 50
lr = args.lr
l2_coef = 0.0
drop_prob = 0.0
hid_units = args.hid_units
sparse = True
LP = (args.pretrain_method == 'LP')

# 损失函数
b_xent = nn.BCEWithLogitsLoss()
xent = nn.CrossEntropyLoss()

nonlinearity = 'prelu'  # special name to separate parameters

dataset = args.dataset
device = torch.device("cuda")

# early stopping 相关
best = 1e9
best_t = 0
firstbest = 0
cnt_wait = 0

num_layers_num = args.layers_num

# 预训练数据缓存容器
features = []
adjs = []
aug_adjs = []
aug_features = []
negetive_samples = []
lbls = []
negetive_sample = torch.tensor(0.0)

print(pretrain_dataset_names)

# 预训练“图”的数量：
# 原实现把 graphId 融入计数（多图数据集/多图选择的情形）
num_pretrain_dataset_num = len(pretrain_dataset_names)
num_pretrain_dataset_num = len(pretrain_dataset_names) + len(args.graphId) - 1

# 为每个预训练数据集创建 DataLoader（本项目多数是单图数据集，但写法比较通用）
pretrain_loaders = [DataLoader(load_dataset(dataset)) for dataset in pretrain_dataset_names]

unify_dim = args.unify_dim

# 日志与输出文件
logfile = os.path.join(current_dir, 'log.txt')
save_dir = os.path.join(parent_directory, 'checkpoints')
result_dir = os.path.join(parent_directory, 'result')
cache_dir = os.path.join(parent_directory, 'cache')
os.makedirs(save_dir, exist_ok=True)
os.makedirs(result_dir, exist_ok=True)
os.makedirs(cache_dir, exist_ok=True)

# 从 graphId 生成字符串（用于区分多图设置）
graphids = ''
for id in args.graphId:
    graphids += str(id) + '_'

# 用一堆超参组合出实验名，作为 checkpoint/csv 的文件名
set_name = (
    f'model_{args.downstream_task}_{args.pretrain_method}_{pretrain_dataset_str}_'
    f'{args.alpha}_{args.beta}_{args.ablation_pre}_{args.ablation_down}_'
    f'{args.unify_dim}_{args.hid_units}_{args.lr}_{args.backbone}'
)
save_name = os.path.join(save_dir, f'{set_name}.pkl')
csv_name = os.path.join(result_dir, f'{set_name}.csv')
reliability_visual_dir = os.path.join(result_dir, 'reliability_vis', set_name)

logging.basicConfig(
    format='%(asctime)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s',
    level=logging.DEBUG,
    filename=logfile,
    filemode='a',
)

# ------------------- 模型构建 -------------------
# PrePrompt: 预训练阶段的主模型（内部通常包含 GNN 编码器 + prompt/融合模块等）
model = PrePrompt(
    unify_dim,
    hid_units,
    nonlinearity,
    num_pretrain_dataset_num,
    num_layers_num,
    0.1,
    type_=args.combinetype,
    backbone=args.backbone,
    alpha=args.alpha,
    ablation=args.ablation_pre,
    reliability_loss=bool(args.reliability_loss),
    reliability_mode=args.reliability_mode,
    reliability_visualize=bool(args.reliability_visualize),
    reliability_visual_dir=reliability_visual_dir,
    reliability_visual_interval=args.reliability_visual_interval,
    reliability_log_interval=args.reliability_log_interval,
    reliability_objective=args.reliability_objective,
).cuda()

# 将 LP 温度传递给 preprompt 模块的全局默认值（preprompt.compareloss 使用）
try:
    preprompt.DEFAULT_LP_TEMP = args.lp_temp
except Exception:
    pass

test_idx_num = 100
# 选择参与预训练的图 id（针对多图数据集/或 loader zip 的第几个图）
target_graph_id = args.graphId

# ------------------- (可选)跳过预训练，直接加载 checkpoint -------------------
try:
    print(args.skip_pretrain)
    assert args.skip_pretrain == 1, 'try to use trained models'
    print(f'loading model from {save_name}')
    model.load_state_dict(load_state_dict_trusted(save_name))
except Exception as e:
    print(f'pretrain checkpoint load failed, start pretraining: {e}')
    # ------------------- 预训练数据准备（特征/邻接/增强/负采样）-------------------
    for step, datas in enumerate(zip(*pretrain_loaders)):
        step_start = time.time()
        print(f'[execute] step={step} start')
        # 只训练指定的图 id
        if (step + 1) not in target_graph_id:
            continue

        # 先把本 step 中所有预训练数据的 feature/adj 读入内存，便于构造跨域 mean 负例
        features_step = []
        adjs_step = []
        # 先加载/缓存原始 feature/adj
        for pretrain_dataset_name, data in zip(pretrain_dataset_names, datas):
            ds_start = time.time()
            print(f"[execute] step={step} loading_dataset={pretrain_dataset_name}")
            if not (
                os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_feature.pt')
                and os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_adj.pt')
            ):
                print(f"[execute] cache_miss={pretrain_dataset_name} -> process_tu + PCA")
                feature, adj = process.process_tu(data, data.x.shape[1])
                feature = torch.FloatTensor(pca_compression(feature, k=unify_dim))
                torch.save(feature, f'{cache_dir}/{pretrain_dataset_name}_feature.pt')
                torch.save(adj, f'{cache_dir}/{pretrain_dataset_name}_adj.pt')
                print(f"[execute] cache_saved={pretrain_dataset_name} feature/adj")
            else:
                print(f"[execute] cache_hit={pretrain_dataset_name} feature/adj")

            feature_i, adj_i = (
                torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_feature.pt'),
                torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_adj.pt'),
            )
            features_step.append(feature_i)
            adjs_step.append(adj_i)
            print(f"[execute] loaded_dataset={pretrain_dataset_name} elapsed={time.time() - ds_start:.2f}s feature_shape={tuple(feature_i.shape)} adj_shape={tuple(adj_i.shape)}")

        # 对每个数据集生成增强视图，按 graphcl_mode 选择不同 batch 组织方式
        domain_augments = []
        for idx_ds, (pretrain_dataset_name, feature, adj) in enumerate(zip(pretrain_dataset_names, features_step, adjs_step)):
            if args.pretrain_method == 'GRAPHCL':
                if args.graphcl_mode in ('cross_domain_node_graph', 'graph_proto'):
                    print(f"[execute] build_domain_aug dataset={pretrain_dataset_name}")
                    if not os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_domain_aug.pt'):
                        feat_raw, adj_raw, aug_adj1, aug_adj2 = aug.build_domain_aug(adj, feature, sparse, drop_percent)
                        torch.save((feat_raw, adj_raw, aug_adj1, aug_adj2), f'{cache_dir}/{pretrain_dataset_name}_domain_aug.pt')
                        print(f"[execute] saved domain aug cache for {pretrain_dataset_name} -> {cache_dir}/{pretrain_dataset_name}_domain_aug.pt")

                    feat_raw, adj_raw, aug_adj1, aug_adj2 = torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_domain_aug.pt')
                    domain_augments.append((feat_raw, adj_raw, aug_adj1, aug_adj2))
                else:
                    # 保留原始 GRAPHCL：两份增强视图 + 打乱特征负例 + BCE 分类标签
                    if not (
                        os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_aug_feature.pt')
                        and os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_aug_adj.pt')
                        and os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_lbl.pt')
                    ):
                        aug_feature, aug_adj, lbl = aug.build_aug(adj, feature, sparse, drop_percent)
                        torch.save(aug_feature, f'{cache_dir}/{pretrain_dataset_name}_aug_feature.pt')
                        torch.save(aug_adj, f'{cache_dir}/{pretrain_dataset_name}_aug_adj.pt')
                        torch.save(lbl, f'{cache_dir}/{pretrain_dataset_name}_lbl.pt')
                        print(f"[execute] saved original GRAPHCL cache for {pretrain_dataset_name} at {cache_dir}/{pretrain_dataset_name}_aug_*.pt")

                    aug_feature, aug_adj, lbl = (
                        torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_aug_feature.pt'),
                        torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_aug_adj.pt'),
                        torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_lbl.pt'),
                    )
                    aug_features.append(aug_feature)
                    aug_adjs.append(aug_adj)
                    lbls.append(lbl)

            # splitLP：每个数据集单独做负采样缓存（不变）
            if args.pretrain_method == 'splitLP':
                if not os.path.exists(f'{cache_dir}/{pretrain_dataset_name}_negetive_sample.pt'):
                    negetive_sample = preprompt.prompt_pretrain_sample(adj, 50)
                    torch.save(negetive_sample, f'{cache_dir}/{pretrain_dataset_name}_negetive_sample.pt')
                negetive_sample = torch_load_trusted(f'{cache_dir}/{pretrain_dataset_name}_negetive_sample.pt')
                negetive_samples.append(negetive_sample)

            # 邻接统一做归一化并缓存到全局列表
            adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))
            features.append(feature)
            adjs.append(adj)

        if args.pretrain_method == 'GRAPHCL' and args.graphcl_mode in ('cross_domain_node_graph', 'graph_proto'):
            print(f"[execute] domain batch ready: num_domains={len(domain_augments)}, anchor_positive_views=2, negatives_per_anchor={len(domain_augments)-1}, elapsed={time.time() - step_start:.2f}s")

        # ----------- LP：把多个预训练数据集合并成 block-diagonal 大图后做负采样 -----------
        if args.pretrain_method == 'LP':
            combinedadj = process.combine_dataset_list_sp(adjs)
            print('combinedadj', combinedadj.shape)
            negetive_sample = preprompt.prompt_pretrain_sample(combinedadj, args.negative_samples_num)

    # ------------------- 优化器 & 搬到 GPU -------------------
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=l2_coef)
    # Use mixed precision to reduce GPU memory usage
    scaler = GradScaler()
    # 是否使用 AMP；若设备/算子不兼容，会在第一次错误后切换为 False
    use_amp = True
    if torch.cuda.is_available():
        print('Using CUDA')
        model = model.cuda()

        # 不把所有大张量一次性搬到 GPU，改为在进入训练循环前统一搬运一次，减少循环内开销

    # 统一把训练中会反复用到的 batch 搬到 device，避免每个 epoch 重复 .cuda()
    if args.pretrain_method == 'GRAPHCL':
        if args.graphcl_mode in ('cross_domain_node_graph', 'graph_proto'):
            if torch.cuda.is_available():
                domain_augments = [
                    (feat_raw.cuda(), adj_raw.cuda(), aug_adj1.cuda(), aug_adj2.cuda())
                    for feat_raw, adj_raw, aug_adj1, aug_adj2 in domain_augments
                ]
        else:
            if torch.cuda.is_available():
                aug_features = [t.cuda() for t in aug_features]
                aug_adjs = [t.cuda() for t in aug_adjs]
                lbls = [t.cuda() for t in lbls]

    # ------------------- 预训练循环（early stopping）-------------------
    for epoch in range(nb_epochs):
        # 这里每轮都重设 seed，保证增强/负采样等随机过程在 epoch 间可复现
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        if epoch % args.log_epoch_interval == 0 and args.pretrain_method == 'GRAPHCL':
            print(f"[execute] current_mode={args.graphcl_mode}")

        loss = 0
        model.train()
        optimiser.zero_grad()

        if args.pretrain_method == 'GRAPHCL':
            if args.graphcl_mode in ('cross_domain_node_graph', 'graph_proto'):
                if epoch % args.log_epoch_interval == 0:
                    if args.graphcl_mode == 'cross_domain_node_graph':
                        mode_desc = 'cross-domain node-graph contrast'
                    else:
                        mode_desc = 'graph prototype contrast'
                    print(
                        f"[execute] {mode_desc} enabled: "
                        f"anchor=node_emb; positive/negative=graph_emb(meanpool(GCN(node_emb))); "
                        f"positives=2, negatives={len(domain_augments)-1} domains, mode={args.graphcl_mode}"
                    )
                samples = {
                    'mode': args.graphcl_mode,
                    'domain_augments': domain_augments,
                    'temperature': args.graphcl_temperature,
                    'log_shapes': epoch % args.log_epoch_interval == 0,
                }
                if epoch % args.log_epoch_interval == 0:
                    print(
                        f"[execute] GRAPHCL node-graph batch -> {len(domain_augments)} domains, "
                        f"format=1 node anchor + 2 graph positives + {len(domain_augments)-1} graph negatives, mode={args.graphcl_mode}"
                    )
                loss = model(features, adjs, sparse, None, None, None, None, samples=samples)
            else:
                # 原始 GRAPHCL：node-level 分类标签
                if epoch % args.log_epoch_interval == 0:
                    print(f"[execute] GRAPHCL original mode active, num_domains={len(aug_features)}")
                if use_amp:
                    try:
                        with autocast():
                            loss = model(aug_features, aug_adjs, sparse, None, None, None, lbls, None)
                    except RuntimeError as e:
                        msg = str(e)
                        if 'CUBLAS_STATUS_INVALID_VALUE' in msg or 'cublas' in msg.lower() or 'half' in msg.lower():
                            print('[AMP] encountered cublas/half precision error, disabling AMP for remainder of run:', msg)
                            torch.cuda.empty_cache()
                            use_amp = False
                            loss = model(aug_features, aug_adjs, sparse, None, None, None, lbls, None)
                        else:
                            raise
                else:
                    loss = model(aug_features, aug_adjs, sparse, None, None, None, lbls, None)

        # LP / splitLP: 传入负采样 samples
        if args.pretrain_method == 'LP' or args.pretrain_method == 'splitLP':
            loss = model(features, adjs, sparse, None, None, None, None, samples=negetive_samples)

        if torch.cuda.is_available():
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
        else:
            loss.backward()
            optimiser.step()

        print('Loss:[{:.8f}]'.format(loss))
        # 基于 loss 的 early stopping，并保存最优 checkpoint
        if loss < best:
            firstbest = 1
            best = loss
            best_t = epoch
            cnt_wait = 0
            torch.save(model.state_dict(), save_name)
        else:
            cnt_wait += 1

        if cnt_wait == patience:
            print('Early stopping!')
            break
        print('Loading {}th epoch'.format(best_t))
        # 清理本 step 的 CUDA 临时变量并回收显存
        if torch.cuda.is_available():
            try:
                del aug_features_cuda
                del aug_adjs_cuda
                del lbls_cuda
            except Exception:
                pass
            torch.cuda.empty_cache()


# ------------------- 下游评测准备 -------------------
print('#' * 50)
print('PreTrain datasets are ', pretrain_dataset_names)
print('Downastream dataset is ', args.dataset)
logging.info('#' * 50)
logging.info('PreTrain datasets are ')
logging.info(pretrain_dataset_names)
logging.info('Downastream dataset is ')
logging.info(args.dataset)

# 加载下游数据集并提取特征/邻接
# 注：这里使用 DataLoader 遍历，但大多数情况下 downstream_dataset 只有一张图

downstream_dataset = load_dataset(args.dataset)
print(downstream_dataset)
downstream_loader = DataLoader(downstream_dataset)
for data in downstream_loader:
    print(data)

    features, adj = process.process_tu(data, data.x.shape[1])
    print('process done')
    features = torch.FloatTensor(pca_compression(features, k=unify_dim)).cuda()

    # 归一化 + 自环
    adj = process.normalize_adj(adj + sp.eye(adj.shape[0]))

    # 默认取最后 100 个节点作为测试集（不是标准划分，仅作示例/实现设定）
    idx_test = range(int(data.y.shape[0] - test_idx_num), data.y.shape[0])
    labels = data.y

    # 统计类别数
    data = np.array(data.y)
    np.unique(data)
    nb_classes = len(np.unique(data))
    print('nb_classes', nb_classes)

    # downstream_task=graph 时，测试集也要构造子图 batch
    if args.downstream_task == 'graph':
        from downprompt import downprompt_graph as downprompt

        # 这里传入 dense adjacency（adj.todense().A）并设置 sparse=False
        test_subgraph = process.build_subgraph(adj.todense().A, torch.tensor(idx_test), False)
        test_index = test_subgraph['idx'].cuda()
        test_batch = test_subgraph['batch'].cuda()
    else:
        from downprompt import downprompt

    # 把邻接转 torch sparse（供 GNN 前向）
    if sparse:
        adj = process.sparse_mx_to_torch_sparse_tensor(adj).cuda()
    else:
        adj = torch.FloatTensor(adj.todense()).cuda()

# 加载最优预训练模型并计算 embedding
print(f'loading model from {save_name}')
model.load_state_dict(load_state_dict_trusted(save_name))
model = model.cuda()

# model.embed 返回 embedding；embeds[0, idx] 是节点 idx 的表示
embeds, _ = model.embed(features, adj, sparse, None, LP)

# 下游学习率列表（当前只尝试一个值）
downstreamlrlist = [0.001]

# 测试节点的 embedding（仅用于调试/备用）
test_embs = embeds[0, idx_test]

# ------------------- few-shot 下游评测循环 -------------------
for downstreamlr in downstreamlrlist:
    test_lbls = labels[idx_test].cuda()
    accs = []
    macrof = []
    microf = []
    print('-' * 100)

    for shotnum in range(1, shot_num + 1):
        tot = torch.zeros(1).cuda()
        accs = []
        macrof = []
        microf = []

        cnt_wait = 0
        best = 1e9
        best_t = 0
        print("shotnum", shotnum)

        # 100 个 few-shot split（与 generate_fewshot.py 对应）
        for i in tqdm(range(100)):
            # 从预训练模型中取出 prompt/融合相关的权重，让下游头使用
            fea_pretext_weights, str_pretext_weights, combines = model.get_weights()

            # 下游 combines 追加 beta（该逻辑依赖 downprompt 的实现约定）
            combines.append(args.beta)

            # 构造下游分类头（downprompt / downprompt_graph）
            ft_in_arg = hid_units
            log = downprompt(
                ft_in_arg,
                nb_classes,
                unify_dim,
                num_layers_num,
                fea_pretext_weights,
                str_pretext_weights,
                combines,
                args.combinetype,
                args.ablation_down,
            ).cuda()

            log.train()

            # 读取 few-shot 训练集（graph 任务还需读取 batch）
            if args.downstream_task == 'graph':
                idx_train = torch.load(
                    "data/fewshot_{}_graph/{}-shot_{}/{}/idx.pt".format(
                        args.dataset.lower(), shotnum, args.dataset.lower(), i
                    )
                ).type(torch.long).cuda()

                batch_train = torch.load(
                    "data/fewshot_{}_graph/{}-shot_{}/{}/batch.pt".format(
                        args.dataset.lower(), shotnum, args.dataset.lower(), i
                    )
                ).type(torch.long).cuda()

                lbls_train = torch.load(
                    "data/fewshot_{}_graph/{}-shot_{}/{}/labels.pt".format(
                        args.dataset.lower(), shotnum, args.dataset.lower(), i
                    )
                ).type(torch.long).squeeze().cuda()

            else:
                idx_train = torch.load(
                    "data/fewshot_{}/{}-shot_{}/{}/idx.pt".format(args.dataset.lower(), shotnum, args.dataset.lower(), i)
                ).type(torch.long).cuda()

                lbls_train = torch.load(
                    "data/fewshot_{}/{}-shot_{}/{}/labels.pt".format(args.dataset.lower(), shotnum, args.dataset.lower(), i)
                ).type(torch.long).squeeze().cuda()

            # 取训练节点 embedding（这里只是取出来，后面真正训练时 downprompt 内部可能还会重新编码）
            pretrain_embs = embeds[0, idx_train]

            opt = torch.optim.Adam(log.parameters(), lr=downstreamlr)
            log = log.cuda()
            best = 1e9
            best_acc = torch.zeros(1).cuda()

            # 在 few-shot 训练集上训练分类头，最多 400 step，并用 loss 做 early stopping
            for _ in range(400):
                opt.zero_grad()
                if args.downstream_task == 'graph':
                    logits = log(features, adj, sparse, model.gcn, idx_train, batch_train, lbls_train, 1).float().cuda()
                else:
                    logits = log(features, adj, sparse, model.gcn, idx_train, lbls_train, 1).float().cuda()

                loss = xent(logits, lbls_train)
                if loss < best:
                    best = loss
                    cnt_wait = 0
                else:
                    cnt_wait += 1
                if cnt_wait == patience:
                    # print('Early stopping!')
                    break

                loss.backward()
                opt.step()

            # 在测试集上推理
            if args.downstream_task == 'graph':
                logits = log(features, adj, sparse, model.gcn, test_index, test_batch)
            else:
                logits = log(features, adj, sparse, model.gcn, idx_test)

            preds = torch.argmax(logits, dim=1).cuda()
            acc = torch.sum(preds == test_lbls).float() / test_lbls.shape[0]

            # F1 在 CPU 上用 sklearn 计算
            preds_cpu = preds.cpu().numpy()
            test_lbls_cpu = test_lbls.cpu().numpy()
            micro_f1 = f1_score(test_lbls_cpu, preds_cpu, average='micro')
            macro_f1 = f1_score(test_lbls_cpu, preds_cpu, average='macro')

            microf.append(micro_f1 * 100)
            macrof.append(macro_f1 * 100)
            accs.append(acc * 100)
            tot += acc

        # 统计 100 次 split 的均值/方差并写日志/CSV
        print('-' * 100)
        print('Average accuracy:[{:.4f}]'.format(tot.item() / 100))
        accs_tensor = torch.stack(accs)
        acc_mean = accs_tensor.mean().item()
        acc_std = accs_tensor.std().item()
        microf_mean = sum(microf) / len(microf)
        macrof_mean = sum(macrof) / len(macrof)
        microf_std = torch.std(torch.tensor(microf)).item()
        macrof_std = torch.std(torch.tensor(macrof)).item()
        print('Mean:[{:.4f}]'.format(acc_mean))
        print('Std :[{:.4f}]'.format(acc_std))
        print('-' * 100)
        logging.info('-' * 100)
        logging.info('Mean:[{:.4f}]'.format(accs_tensor.mean().item()))
        logging.info('Std :[{:.4f}]'.format(accs_tensor.std().item()))
        logging.info('-' * 100)

        with open(f'{csv_name}', mode='a', newline='', encoding='utf-8-sig') as file:
            writer = csv.writer(file, dialect="excel")

            acc_mean_formatted = f"{acc_mean:.3f}"
            acc_std_formatted = f"{acc_std:.3f}"
            microf_mean_formatted = f"{microf_mean:.3f}"
            macrof_mean_formatted = f"{macrof_mean:.3f}"
            microf_std_formatted = f"{microf_std:.3f}"
            macrof_std_formatted = f"{macrof_std:.3f}"

            writer.writerow(
                [
                    pretrain_dataset_str,
                    downstream_dataset,
                    acc_mean_formatted,
                    acc_std_formatted,
                    microf_mean_formatted,
                    microf_std_formatted,
                    macrof_mean_formatted,
                    macrof_std_formatted,
                ]
            )
