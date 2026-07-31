import inspect
import logging
import os
import random
import shutil
import sys
import heapq
from copy import deepcopy
from math import exp

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix
from tensorboardX import SummaryWriter
from torch import nn
import seaborn as sns
from itertools import combinations

def noise_visual(args, y_train_real, y_train_noisy, dict_users, easy_noisy_cliset, hard_noisy_cliset):
    cm_train = confusion_matrix(y_train_real, np.argmax(y_train_noisy, axis=1))
    logging.info(cm_train)
    # 绘制热图
    fig = sns.heatmap(cm_train, annot=True, cmap='YlGn', square=True, cbar=True, fmt='d')
    plt.title('T = 10')
    heatmap = fig.get_figure()
    heatmap.savefig("T = 10", dpi=400)
    # fig, axes = plt.subplots(2, args.num_users//2, sharex=False, sharey=True)

    # for i, ax in enumerate(axes):
    #     for j, ax2 in enumerate(ax):
    #         idx = list(dict_users[i*args.num_users//2 + j])
    #         logging.info(f'client:{i*args.num_users//2 + j}')
    #         conf_matrix = confusion_matrix(y_train_real[idx], np.argmax(y_train_noisy, axis=1)[idx], labels=list(range(args.n_classes)))
    #         logging.info(conf_matrix)
    #         im = ax2.imshow(conf_matrix, cmap=plt.cm.hot_r)
    #         ax2.set_yticks([])
    #         ax2.set_xticks([])
    #         divider = make_axes_locatable(ax2)
    #         cax = divider.append_axes("right", size="5%", pad=0.3)
    #         plt.colorbar(im, cax=cax)

    for n,i in enumerate(list(easy_noisy_cliset)):
        if n==0:
            easy_idx = set(dict_users[i])
        else:
            easy_idx = set(dict_users[i]) | easy_idx
    for n,i in enumerate(list(hard_noisy_cliset)):
        if n==0:
            hard_idx = set(dict_users[i])
        else:
            hard_idx = set(dict_users[i]) | hard_idx
    logging.info(f'easy_client:{list(easy_noisy_cliset)}')
    conf_matrix_easy = confusion_matrix(y_train_real[list(easy_idx)], np.argmax(y_train_noisy, axis=1)[list(easy_idx)],
                                   labels=list(range(args.n_classes)))
    logging.info(conf_matrix_easy)
    logging.info(f'hard_client:{list(hard_noisy_cliset)}')
    conf_matrix_hard = confusion_matrix(y_train_real[list(hard_idx)], np.argmax(y_train_noisy, axis=1)[list(hard_idx)],
                                        labels=list(range(args.n_classes)))
    logging.info(conf_matrix_hard)

    fig, ax2 = plt.subplots(1, 1, sharex=False, sharey=True)
    im = ax2.imshow(conf_matrix_easy, cmap=plt.cm.hot_r)
    ax2.set_yticks([])
    ax2.set_xticks([])
    divider = make_axes_locatable(ax2)
    cax = divider.append_axes("right", size="5%", pad=0.3)
    plt.colorbar(im, cax=cax)
    plt.show()
    fig.savefig(f'conf_matrix_easy')
    plt.close(fig)

    fig, ax2 = plt.subplots(1, 1, sharex=False, sharey=True)
    im = ax2.imshow(conf_matrix_hard, cmap=plt.cm.hot_r)
    ax2.set_yticks([])
    ax2.set_xticks([])
    divider = make_axes_locatable(ax2)
    cax = divider.append_axes("right", size="5%", pad=0.3)
    plt.colorbar(im, cax=cax)
    plt.show()
    fig.savefig(f'conf_matrix_hard')
    plt.close(fig)



def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# def max_m_indices(arr, m):
#     max_m_values = heapq.nlargest(m, arr)
#     max_m_indices = [arr.index(value) for value in max_m_values]
#     return max_m_indices
def max_m_indices(lst, n):
    # 获取列表中元素及其索引的列表
    elements_with_indices = list(enumerate(lst))
    # 按元素值降序排序
    sorted_elements = sorted(elements_with_indices, key=lambda x: x[1], reverse=True)
    # 选取前 n 个元素
    top_n_elements = sorted_elements[:n]
    # 返回索引
    return [index for index, value in top_n_elements]


def min_n_indices(lst, n):
    # 获取列表中元素及其索引的列表
    elements_with_indices = list(enumerate(lst))
    # 按元素值升序排序
    sorted_elements = sorted(elements_with_indices, key=lambda x: x[1])
    # 选取前 n 个元素
    bottom_n_elements = sorted_elements[:n]
    # 返回索引
    return [index for index, value in bottom_n_elements]
# def min_n_indices(arr, n):
#     min_n_values = heapq.nsmallest(n, arr)
#     min_n_indices = [arr.index(value) for value in min_n_values]
#     return min_n_indices

def compute_tensor_c(tensor_a, tensor_b, sim_glob):
    selected_sim_glob_rows = sim_glob[tensor_b]
    multiplied_elements = tensor_a * selected_sim_glob_rows
    selected_elements = multiplied_elements.gather(1, tensor_b.unsqueeze(1))
    mask = torch.arange(tensor_a.size(1)).to(tensor_b.device) != tensor_b.unsqueeze(1)
    other_elements_sum = multiplied_elements.masked_select(mask).reshape(tensor_a.size(0), -1).sum(dim=1, keepdim=True)
    tensor_c = selected_elements - other_elements_sum
    return tensor_c


def set_output_files(args):
    outputs_dir = str(args.dataset) + '_' + str(
        args.alpha_dirichlet) + '_' + str(args.n_clients) + '_' + str(args.model) + '_para'
    if not os.path.exists(outputs_dir):
        os.mkdir(outputs_dir)
    exp_dir = os.path.join(outputs_dir, args.exp + '_' +
                           str(args.batch_size) + '_' + str(args.base_lr) + '_' + str(args.local_ep))
    if not os.path.exists(exp_dir):
        os.mkdir(exp_dir)
    models_dir = os.path.join(exp_dir, 'models')
    if not os.path.exists(models_dir):
        os.mkdir(models_dir)
    logs_dir = os.path.join(exp_dir, 'logs')
    if not os.path.exists(logs_dir):
        os.mkdir(logs_dir)
    tensorboard_dir = os.path.join(exp_dir, 'tensorboard')
    # if not os.path.exists(tensorboard_dir):
    #     os.mkdir(tensorboard_dir)
    code_dir = os.path.join(exp_dir, 'code')
    if os.path.exists(code_dir):
        shutil.rmtree(code_dir)  # 递归删除
    # os.mkdir(code_dir)
    shutil.copytree("/home/szb/EyePACS/utils/", code_dir)
    shutil.copy2("/home/szb/EyePACS/main.py", code_dir)
    # shutil.make_archives(code_dir, 'zip', base_dir='/home/szb/multilabel/')

    logging.basicConfig(filename=logs_dir+'/logs.txt', level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    writer = SummaryWriter(tensorboard_dir)
    return writer, models_dir


def add_random_noise(args, y_train, dict_users):   # random noise
    np.random.seed(args.seed)

    gamma_s = np.random.binomial(1, args.level_n_system, args.n_clients)
    gamma_c_initial = np.random.rand(args.n_clients)
    gamma_c_initial = (args.level_n_upperb - args.level_n_lowerb) * gamma_c_initial + args.level_n_lowerb
    gamma_c = gamma_s * gamma_c_initial

    y_train_noisy = deepcopy(y_train)

    real_noise_level = np.zeros(args.n_clients)
    avg_noise_ratio = 0
    for k, i in enumerate(np.where(gamma_c > 0)[0]):
        sample_idx = np.array(list(dict_users[i]))
        prob = np.random.rand(len(sample_idx))
        noisy_idx = np.where(prob <= gamma_c[i])[0]
        y_train_noisy[sample_idx[noisy_idx]] = F.one_hot(torch.from_numpy(np.random.randint(0, args.n_classes, len(noisy_idx))), num_classes=args.n_classes).numpy()
        comparison_results = []
        for row1, row2 in zip(y_train[sample_idx], y_train_noisy[sample_idx]):
            comparison_results.append(np.array_equal(row1, row2))
        noise_ratio = 1-np.mean(comparison_results)
        logging.info("Client %d, noise level: %.4f, real noise ratio: %.4f" % (
            i, gamma_c[i], noise_ratio))
        real_noise_level[i] = noise_ratio
        avg_noise_ratio += noise_ratio
    logging.info("avg real noise ratio: %.4f" % (avg_noise_ratio / (k + 1)))
    return (y_train_noisy, gamma_s, real_noise_level)


def softmax(x):
    x_exp = np.exp(x)
    return x_exp / np.sum(x_exp, axis=1, keepdims=True)


def add_ordinal_noise(args, y_train, dict_users):   # random noise
    np.random.seed(args.seed)

    gamma_s = np.random.binomial(1, args.level_n_system, args.n_clients)
    gamma_c_initial = np.random.rand(args.n_clients)
    gamma_c_initial = (args.level_n_upperb - args.level_n_lowerb) * gamma_c_initial + args.level_n_lowerb
    gamma_c = gamma_s * gamma_c_initial

    y_train_noisy = deepcopy(y_train)

    real_noise_level = np.zeros(args.n_clients)
    Nij = np.ones((args.n_clients, args.n_classes, args.n_classes))  # transmition matrix
    ri = [3.1, 3.4, 3.8, 4.2, 4.6, 5, 5.4, 5.8, 6.2, 6.6]  # control sharpness(larger->sharper)
    # ri = [5]*args.n_clients
    for client in range(len(Nij)):
        for i in range(len(Nij[0])):
            for j in range(len(Nij[0][0])):
                if i == j:
                    Nij[client][i][j] = ri[client]
                else:
                    Nij[client][i][j] = ri[client] / (exp(abs(i - j))**(1/8))
        Nij[client] = softmax(Nij[client])
        logging.info("Client %d, matrix: %s" % (client, Nij[client]))

    # input()
    avg_noise_ratio = 0
    for k, i in enumerate(np.where(gamma_c > 0)[0]):
        sample_idx = np.array(list(dict_users[i]))
        prob = np.random.rand(len(sample_idx))
        noisy_idx = np.where(prob <= gamma_c[i])[0]
        ori_label = np.argmax(y_train_noisy[sample_idx[noisy_idx]], axis=1)
        # print(ori_label)
        for l in range(len(ori_label)):
            label = ori_label[l]
            # ori_label[l] = random.choices([0,1,2,3,4], k=1, weights=Nij[i][label])[0]
            ori_label[l] = random.choices([0, 1, 2, 3, 4, 5, 6, 7], k=1, weights=Nij[i][label])[0]
        # print(ori_label)
        # input()
        y_train_noisy[sample_idx[noisy_idx]] = F.one_hot(torch.from_numpy(ori_label), num_classes=args.n_classes).numpy()
        comparison_results = []
        for row1, row2 in zip(y_train[sample_idx], y_train_noisy[sample_idx]):
            comparison_results.append(np.array_equal(row1, row2))
        noise_ratio = 1-np.mean(comparison_results)
        logging.info("Client %d, noise level: %.4f, real noise ratio: %.4f" % (
            i, gamma_c[i], noise_ratio))
        avg_noise_ratio += noise_ratio
        real_noise_level[i] = noise_ratio
    logging.info("avg real noise ratio: %.4f" % (avg_noise_ratio/(k+1)))
    return (y_train_noisy, gamma_s, real_noise_level)


def get_output(loader, net, args, softmax=False, criterion=None):
    net.eval()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with torch.no_grad():
        for i, sample in enumerate(loader):
            images = sample[0].to(args.device)
            labels = sample[1].to(args.device)
            if softmax == True:
                outputs = net(images)
                outputs = F.softmax(outputs, dim=1)
            else:
                _, outputs = net(images)
            if criterion is not None:
                loss = criterion(outputs, labels)
            if i == 0:
                output_whole = np.array(outputs.cpu())
                if criterion is not None:
                    loss_whole = np.array(loss.cpu())
            else:
                output_whole = np.concatenate(
                    (output_whole, outputs.cpu()), axis=0)
                if criterion is not None:
                    loss_whole = np.concatenate(
                        (loss_whole, loss.cpu()), axis=0)
    if criterion is not None:
        return output_whole, loss_whole
    else:
        return output_whole


def DaAgg(w, dict_len, clean_clients, noisy_clients):
    client_weight = np.array(dict_len)
    client_weight = client_weight / client_weight.sum()
    distance = np.zeros(len(dict_len))
    for n_idx in noisy_clients:
        dis = []
        for c_idx in clean_clients:
            dis.append(model_dist(w[n_idx], w[c_idx]))
        distance[n_idx] = min(dis)
    distance = distance / distance.max()
    client_weight = client_weight * np.exp(-distance)
    client_weight = client_weight / client_weight.sum()
    w_avg = deepcopy(w[0])
    for k in w_avg.keys():
        w_avg[k] = w_avg[k] * client_weight[0]
        for i in range(1, len(w)):
            w_avg[k] += w[i][k] * client_weight[i]
    return w_avg


def model_dist(w_1, w_2):
    assert w_1.keys() == w_2.keys(), "Error: cannot compute distance between dict with different keys"
    dist_total = torch.zeros(1).float()
    for key in w_1.keys():
        if "int" in str(w_1[key].dtype):
            continue
        dist = torch.norm(w_1[key] - w_2[key])
        dist_total += dist.cpu()

    return dist_total.cpu().item()


def sigmoid_rampup(current, begin, end):
    """Exponential rampup from https://arxiv.org/abs/1610.02242"""
    current = np.clip(current, begin, end)
    phase = 1.0 - (current-begin) / (end-begin)
    return float(np.exp(-5.0 * phase * phase))


def get_current_consistency_weight(rnd, begin, end):
    # Consistency ramp-up from https://arxiv.org/abs/1610.02242
    return sigmoid_rampup(rnd, begin, end)


class LA_KD(nn.Module):
    def __init__(self, cls_num_list, tau=1):
        super(LA_KD, self).__init__()
        cls_num_list = torch.cuda.FloatTensor(cls_num_list)
        cls_p_list = cls_num_list / cls_num_list.sum()
        m_list = tau * torch.log(cls_p_list + 1e-8)
        self.m_list = m_list.view(1, -1)

    def forward(self, x, target, soft_target, w_kd):
        x_m = x + self.m_list
        log_pred = torch.log_softmax(x_m, dim=-1)
        log_pred = torch.where(torch.isinf(log_pred), torch.full_like(log_pred, 0), log_pred)

        kl = F.kl_div(log_pred, soft_target, reduction='batchmean')
        label = np.argmax(target.cpu(), axis=1)

        return w_kd * kl + (1 - w_kd) * F.nll_loss(log_pred, label.cuda())


def lid_term(X, batch, k=20):
    eps = 1e-6
    X = np.asarray(X, dtype=np.float32)

    batch = np.asarray(batch, dtype=np.float32)
    f = lambda v: - k / (np.sum(np.log(v / (v[-1]+eps)))+eps)
    distances = cdist(X, batch)

    # get the closest k neighbours
    sort_indices = np.apply_along_axis(np.argsort, axis=1, arr=distances)[:, 1:k + 1]
    m, n = sort_indices.shape
    idx = np.ogrid[:m, :n]
    idx[1] = sort_indices
    # sorted matrix
    distances_ = distances[tuple(idx)]
    lids = np.apply_along_axis(f, axis=1, arr=distances_)
    return lids


def cosine_similarity_matrix(a):
    norms = torch.norm(a, dim=1, keepdim=True)
    normalized_a = a / norms
    similarity_matrix = torch.matmul(normalized_a, normalized_a.T)
    similarity_matrix[torch.isnan(similarity_matrix)] = 0.
    return similarity_matrix


def coef(m):
    '''
       使用公式计算相关系数，行向量为样本数，列向量为特征数
    '''
    c = np.cov(m,rowvar=False)					# 分子协方差矩阵
    sigma = m.std(axis=0,ddof=1,keepdims=True)			# 注意ddof...坑
    sigma = sigma.T.dot(sigma)					# 分母标准差矩阵
    return c/sigma


def cosine_similarity(v1, v2):
    dot_product = torch.dot(v1, v2)
    norm_v1 = torch.norm(v1)
    norm_v2 = torch.norm(v2)
    return dot_product / (norm_v1 * norm_v2)


def calculate_cosine_similarity(features, prototypes, tags):
    n = features.size(0)
    cosine_similarities = torch.zeros(n)

    for i in range(n):
        tag = tags[i]
        prototype = prototypes[tag]
        cosine_similarities[i] = cosine_similarity(features[i], prototype).item()
    return cosine_similarities


def mixup(data, data2, targets, alpha):
    indices = torch.randperm(data.size(0))
    data2 = data2[indices]
    targets2 = targets[indices]
    lam = torch.FloatTensor([np.random.beta(alpha, alpha)])
    data = data * lam + data2 * (1 - lam)
    targets = targets * lam + targets2 * (1 - lam)
    return data, targets


def aggregate_modality_prototypes(client_proto_results):
    """
    client_proto_results: list of dict
    每个dict包含:
        flair_proto:   [4, 8, 1, 1, 1]
        t1ce_proto:    [4, 8, 1, 1, 1]
        t1_proto:      [4, 8, 1, 1, 1]
        t2_proto:      [4, 8, 1, 1, 1]
        flair_counter: [4]
        t1ce_counter:  [4]
        t1_counter:    [4]
        t2_counter:    [4]

    return:
        global_proto_dict
    """

    # 初始化全局原型累加器
    global_flair_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float)
    global_t1ce_proto  = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float)
    global_t1_proto    = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float)
    global_t2_proto    = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float)

    # 初始化全局计数器
    global_flair_counter = torch.zeros(4, dtype=torch.float)
    global_t1ce_counter  = torch.zeros(4, dtype=torch.float)
    global_t1_counter    = torch.zeros(4, dtype=torch.float)
    global_t2_counter    = torch.zeros(4, dtype=torch.float)

    # 遍历客户端做加权累加
    for result in client_proto_results:
        flair_proto = result['flair_proto'].cpu()
        t1ce_proto  = result['t1ce_proto'].cpu()
        t1_proto    = result['t1_proto'].cpu()
        t2_proto    = result['t2_proto'].cpu()

        flair_counter = result['flair_counter'].cpu()
        t1ce_counter  = result['t1ce_counter'].cpu()
        t1_counter    = result['t1_counter'].cpu()
        t2_counter    = result['t2_counter'].cpu()

        for c in range(4):
            # flair
            if flair_counter[c] > 0:
                global_flair_proto[c] += flair_proto[c] * flair_counter[c]
                global_flair_counter[c] += flair_counter[c]

            # t1ce
            if t1ce_counter[c] > 0:
                global_t1ce_proto[c] += t1ce_proto[c] * t1ce_counter[c]
                global_t1ce_counter[c] += t1ce_counter[c]

            # t1
            if t1_counter[c] > 0:
                global_t1_proto[c] += t1_proto[c] * t1_counter[c]
                global_t1_counter[c] += t1_counter[c]

            # t2
            if t2_counter[c] > 0:
                global_t2_proto[c] += t2_proto[c] * t2_counter[c]
                global_t2_counter[c] += t2_counter[c]

    # 最后除以总权重，得到加权平均原型
    for c in range(4):
        if global_flair_counter[c] > 0:
            global_flair_proto[c] /= global_flair_counter[c]

        if global_t1ce_counter[c] > 0:
            global_t1ce_proto[c] /= global_t1ce_counter[c]

        if global_t1_counter[c] > 0:
            global_t1_proto[c] /= global_t1_counter[c]

        if global_t2_counter[c] > 0:
            global_t2_proto[c] /= global_t2_counter[c]

    global_proto_dict = {
        'flair_proto': global_flair_proto,
        't1ce_proto': global_t1ce_proto,
        't1_proto': global_t1_proto,
        't2_proto': global_t2_proto,
        'flair_counter': global_flair_counter,
        't1ce_counter': global_t1ce_counter,
        't1_counter': global_t1_counter,
        't2_counter': global_t2_counter,
    }

    return global_proto_dict



def compute_proto_cosine_similarity(global_proto_dict, writer, round_idx):
    """
    global_proto_dict:
    {
        'flair_proto': [4, 8, 1, 1, 1],
        't1ce_proto':  [4, 8, 1, 1, 1],
        't1_proto':    [4, 8, 1, 1, 1],
        't2_proto':    [4, 8, 1, 1, 1],
        'flair_counter': [4],
        't1ce_counter':  [4],
        't1_counter':    [4],
        't2_counter':    [4],
    }

    return:
        inter_modal_sim: 不同模态、同一类别之间的余弦相似度
        intra_modal_sim: 同一模态、不同类别之间的余弦相似度
    """

    modal_names = ['flair', 't1ce', 't1', 't2']

    # 取proto和counter
    proto_dict = {
        modal: global_proto_dict[f'{modal}_proto'].view(4, 8)   # [4,8]
        for modal in modal_names
    }
    counter_dict = {
        modal: global_proto_dict[f'{modal}_counter'].view(4)     # [4]
        for modal in modal_names
    }

    # =========================
    # 1. 各类别下，不同模态间余弦相似度
    # =========================
    inter_modal_sim = {}
    for c in range(4):
        inter_modal_sim[c] = {}
        for m1, m2 in combinations(modal_names, 2):
            # 只有两个模态该类别都存在时才计算
            if counter_dict[m1][c] > 0 and counter_dict[m2][c] > 0:
                p1 = proto_dict[m1][c].unsqueeze(0)   # [1,8]
                p2 = proto_dict[m2][c].unsqueeze(0)   # [1,8]
                sim = F.cosine_similarity(p1, p2, dim=1).item()
                inter_modal_sim[c][f'{m1}_vs_{m2}'] = sim
            else:
                inter_modal_sim[c][f'{m1}_vs_{m2}'] = None

    # =========================
    # 2. 每个模态内，不同类别间余弦相似度
    # =========================
    intra_modal_sim = {}
    for modal in modal_names:
        intra_modal_sim[modal] = {}
        for c1, c2 in combinations(range(4), 2):
            if counter_dict[modal][c1] > 0 and counter_dict[modal][c2] > 0:
                p1 = proto_dict[modal][c1].unsqueeze(0)   # [1,8]
                p2 = proto_dict[modal][c2].unsqueeze(0)   # [1,8]
                sim = F.cosine_similarity(p1, p2, dim=1).item()
                intra_modal_sim[modal][f'class{c1}_vs_class{c2}'] = sim
            else:
                intra_modal_sim[modal][f'class{c1}_vs_class{c2}'] = None

    # global_step 一般用通信轮次 round_idx 或 epoch
    global_step = round_idx

    # =========================
    # 1. 各类别下，不同模态间余弦相似度
    # =========================
    for c, sim_dict in inter_modal_sim.items():
        for k, v in sim_dict.items():
            if v is not None:
                writer.add_scalar(f'proto/inter_modal/class_{c}/{k}', v, global_step)

    # =========================
    # 2. 每个模态内，不同类别间余弦相似度
    # =========================
    for modal, sim_dict in intra_modal_sim.items():
        for k, v in sim_dict.items():
            if v is not None:
                writer.add_scalar(f'proto/intra_modal/{modal}/{k}', v, global_step)


def aggregate_combo_prototypes(global_clients_combo_proto_list, global_clients_combo_counter_list, feat_dim=8, num_combos=15, num_classes=4, writer=None, global_step=None, tb_prefix="Server/ComboProtoSim"):
    """
    参数:
        global_clients_combo_proto_list:
            list，长度 = 客户端数
            每个元素是该客户端的 combo_proto_list
            结构: [15][4]，每个 proto shape = [8,1,1,1]

        global_clients_combo_counter_list:
            list，长度 = 客户端数
            每个元素是该客户端的 combo_counter_list
            结构: [15][4]，每个 counter 是 int

    返回:
        global_combo_proto_list:
            结构同单客户端: [15][4]，每个 proto shape = [8,1,1,1]

        global_combo_counter_list:
            [15][4]，聚合后的总权重
    """

    num_clients = len(global_clients_combo_proto_list)

    def _get_norm_proto(proto):
        """
        proto: [8,1,1,1]
        return: normalized [8] or None
        """
        vec = proto.view(-1).float()
        if torch.norm(vec, p=2).item() < 1e-12:
            return None
        return F.normalize(vec, p=2, dim=0)
    # 初始化全局累计
    global_combo_proto_list = [
        [torch.zeros(feat_dim, 1, 1, 1) for _ in range(num_classes)]
        for _ in range(num_combos)
    ]
    global_combo_counter_list = [
        [0 for _ in range(num_classes)]
        for _ in range(num_combos)
    ]

    # 累加：proto * counter
    for client_id in range(num_clients):
        client_proto_list = global_clients_combo_proto_list[client_id]
        client_counter_list = global_clients_combo_counter_list[client_id]

        for combo_idx in range(num_combos):
            for c in range(num_classes):
                cnt = client_counter_list[combo_idx][c]
                if cnt <= 0:
                    continue

                global_combo_proto_list[combo_idx][c] += client_proto_list[combo_idx][c] * cnt
                global_combo_counter_list[combo_idx][c] += cnt

    # 最后除以总权重
    for combo_idx in range(num_combos):
        for c in range(num_classes):
            total_cnt = global_combo_counter_list[combo_idx][c]
            if total_cnt > 0:
                global_combo_proto_list[combo_idx][c] /= total_cnt

        # -----------------------------
        # 4) 记录相似度到 tensorboard
        # -----------------------------
        if writer is not None and global_step is not None:

            # =========================================================
            # A. 不同客户端之间：同一组合、同一类别，两两余弦相似度
            # tag:
            #   {tb_prefix}/InterClient/{combo_bits}/class_{c}/client_i_vs_client_j
            # =========================================================
            for combo_idx in range(num_combos):
                combo_id = combo_idx + 1
                combo_bits = format(combo_id, "04b")

                for c in range(num_classes):
                    for i in range(num_clients):
                        cnt_i = global_clients_combo_counter_list[i][combo_idx][c]
                        if cnt_i <= 0:
                            continue

                        proto_i = _get_norm_proto(global_clients_combo_proto_list[i][combo_idx][c])
                        if proto_i is None:
                            continue

                        for j in range(i + 1, num_clients):
                            cnt_j = global_clients_combo_counter_list[j][combo_idx][c]
                            if cnt_j <= 0:
                                continue

                            proto_j = _get_norm_proto(global_clients_combo_proto_list[j][combo_idx][c])
                            if proto_j is None:
                                continue

                            sim_ij = torch.dot(proto_i, proto_j).item()

                            writer.add_scalar(
                                f"{tb_prefix}/InterClient/{combo_bits}/class_{c}/client_{i}_vs_client_{j}",
                                sim_ij,
                                global_step
                            )

            # =========================================================
            # B. 同一客户端内部：不同组合之间、同一类别，两两余弦相似度
            # tag:
            #   {tb_prefix}/IntraClient/client_{id}/class_{c}/combo_xxxx_vs_yyyy
            # =========================================================
            for client_id in range(num_clients):
                client_proto_list = global_clients_combo_proto_list[client_id]
                client_counter_list = global_clients_combo_counter_list[client_id]

                for c in range(num_classes):
                    for combo_i in range(num_combos):
                        cnt_i = client_counter_list[combo_i][c]
                        if cnt_i <= 0:
                            continue

                        proto_i = _get_norm_proto(client_proto_list[combo_i][c])
                        if proto_i is None:
                            continue

                        combo_i_bits = format(combo_i + 1, "04b")

                        for combo_j in range(combo_i + 1, num_combos):
                            cnt_j = client_counter_list[combo_j][c]
                            if cnt_j <= 0:
                                continue

                            proto_j = _get_norm_proto(client_proto_list[combo_j][c])
                            if proto_j is None:
                                continue

                            combo_j_bits = format(combo_j + 1, "04b")
                            sim_intra = torch.dot(proto_i, proto_j).item()

                            writer.add_scalar(
                                f"{tb_prefix}/IntraClient/client_{client_id}/class_{c}/combo_{combo_i_bits}_vs_{combo_j_bits}",
                                sim_intra,
                                global_step
                            )
    return global_combo_proto_list, global_combo_counter_list


