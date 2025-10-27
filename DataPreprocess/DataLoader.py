import torch
import warnings
import numpy as np
import os, argparse
import scipy.sparse as sp
from deprecated import deprecated
from torch_geometric.utils import dense_to_sparse
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.utils import  degree, to_scipy_sparse_matrix

class StandardScaler:
    """ Standard the input """
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean

def process_data(data, history_step, future_step):
    x_offsets = np.sort(np.arange(-history_step+1, 1, 1))
    y_offsets = np.sort(np.arange(1, future_step+1, 1))
    x, y = [], []
    num_samples = len(data)
    min_t = abs(min(x_offsets))
    max_t = abs(num_samples - abs(max(y_offsets)))
    for t in range(min_t, max_t):
        x_t = data[t + x_offsets, :, :]
        y_t = data[t + y_offsets, :, 0:1]
        x.append(x_t)
        y.append(y_t)
    x = np.stack(x, axis=0)
    y = np.stack(y, axis=0)
    return torch.from_numpy(np.array(x)).float(), torch.from_numpy(np.array(y)).float()

@deprecated(version='1.0.0', reason="This method is deprecated")
def generate_dataset(X, num_timesteps_input, num_timesteps_output, means, stds):
    # NOTE: 滑动窗口大小为一
    warnings.warn("This method is deprecated", DeprecationWarning)
    indices = [(i, i + (num_timesteps_input + num_timesteps_output)) for i
               in range(X.shape[2] - (num_timesteps_input + num_timesteps_output) + 1)]

    # Save samples
    source, target = [], []
    for i, j in indices:
        source.append(X[:, :, i: i + num_timesteps_input].transpose((0, 2, 1)))
        target.append(X[:, 0, i + num_timesteps_input: j] * stds[0] + means[0])

    return torch.from_numpy(np.array(source)), torch.from_numpy(np.array(target))

def get_normalized_adj(A):
    """
    A_wave = D^{-1/2} * (A+I) * D^{-1/2}
    """
    A = A + np.diag(np.ones(A.shape[0], dtype=np.float32))
    D = np.array(np.sum(A, axis=1)).reshape((-1,))
    D[D <= 10e-5] = 10e-5
    diag = np.reciprocal(np.sqrt(D))
    A_wave = np.multiply(np.multiply(diag.reshape((-1, 1)), A), diag.reshape((1, -1)))
    return A_wave

def Structure_init(node_num, edge_index, n_rw, n_dg):
    """
    作用：基于图的结构信息实现随机游走，计算每个节点的结构特征
    作用：这些特征可以用于图神经网络的初始化，帮助模型更好地捕捉图的结构信息
    """
    A = to_scipy_sparse_matrix(edge_index, num_nodes=node_num)
    D = (degree(edge_index[0], num_nodes=node_num) ** -1.0).numpy()
    Dinv = sp.diags(D)
    RW = A * Dinv
    M = RW

    SE = [torch.from_numpy(M.diagonal()).float()]
    M_power = M
    for _ in range(n_rw - 1):
        M_power = M_power * M
        SE.append(torch.from_numpy(M_power.diagonal()).float())
    SE_rw = torch.stack(SE, dim=-1)

    # PE_degree
    g_dg = (degree(edge_index[0], num_nodes=node_num)).numpy().clip(1, n_dg)
    SE_dg = torch.zeros([node_num, n_dg])
    for i in range(len(g_dg)):
        SE_dg[i, int(g_dg[i] - 1)] = 1
    str_init = SE_rw
    return str_init

def load_data(args, city_name, target=False):
    # 加载数据集：[METR-LA, PEMS-BAY, chengdu, shenzhen]
    data = {'target_flag': target, 'city': city_name}
    data_path = f'./Data/{city_name}/dataset.npy'
    adj_path = f'./Data/{city_name}/matrix.npy'
    batch_size = args.batch_size
    dataset = np.load(data_path)                                # ndarray:(34272, 207, 2)
    adj = np.load(adj_path)                                     # ndarray:(207, 207)
    data['adj_init'] = adj                                      # 邻接矩阵
    print("load:", city_name, "Dataset Shape:", dataset.shape)  # 加载成功

    # 构建邻接矩阵
    adj_mx = torch.from_numpy(adj).float()
    edge_index, edge_attr = dense_to_sparse(adj_mx)
    data['edge_index'], data['edge_attr'] = edge_index, edge_attr

    # 处理时空图
    node_num = adj.shape[0]
    str_dim = args.hidden_dim
    data['A_list'] = torch.from_numpy(get_normalized_adj(adj))
    data['str_init'] = Structure_init(node_num, edge_index, n_rw=str_dim, n_dg=str_dim)

    # 每日数据量
    day_stamp = 0
    if city_name == 'metr-la' or city_name == 'pems-bay':
        day_stamp = 288
    elif city_name == 'chengdu' or city_name == 'shenzhen':
        day_stamp = 144
    else:
        raise Exception("City Name Error")

    # 划分数据集
    if target:                                           # 若为目标城市
        test_size = int(len(dataset) * 0.2)
        val_size = int(len(dataset) * 0.1)
        train_data = dataset[:args.target_day * day_stamp]    # 构造稀缺训练数据 -> 仅取三天数据
        test_data = dataset[-test_size:]                      # 构造正常测试数据
        val_data = dataset[-(val_size+test_size):-test_size]  # 构造正常验证数据
        x_train, y_train = process_data(train_data, args.his_num, args.horizon)
        x_test, y_test = process_data(test_data, args.his_num, args.horizon)
        x_val, y_val = process_data(val_data, args.his_num, args.horizon)
    else:
        x, y = process_data(dataset, args.his_num, args.horizon)
        data['complete_data'] = TensorDataset(x, y)
        data['complete_x'] = x
        data['complete_y'] = y
        train_size = int(len(x) * 0.7)
        test_size = int(len(x) * 0.2)
        x_test, y_test = x[-test_size:], y[-test_size:]
        x_train, y_train = x[:train_size], y[:train_size]
        x_val, y_val = x[train_size:-test_size], y[train_size:-test_size]

    # 封装至字典
    data['train'] = {'x': x_train, 'y': y_train}
    data['test'] = {'x': x_test, 'y': y_test}
    data['val'] = {'x': x_val, 'y': y_val}

    # 数据归一化
    print(data['train']['x'][..., 0].mean(), data['train']['x'][..., 0].std())  # 输出训练数据的均值和方差
    print(data['test']['x'][..., 0].mean(), data['test']['x'][..., 0].std())    # 输出测试数据的均值和方差
    print(data['val']['x'][..., 0].mean(), data['val']['x'][..., 0].std())      # 输出验证数据的均值和方差
    scaler = StandardScaler(mean=data['train']['x'][..., 0].mean(), std=data['train']['x'][..., 0].std())
    for category in ['train', 'test', 'val']:
        data[category]['x'][..., 0] = scaler.transform(data[category]['x'][..., 0])
        data[category]['y'][..., 0] = scaler.transform(data[category]['y'][..., 0])

    # 封装至字典
    data['train_data'] = TensorDataset(data['train']['x'], data['train']['y'])
    data['test_data'] = TensorDataset(data['test']['x'], data['test']['y'])
    data['val_data'] = TensorDataset(data['val']['x'], data['val']['y'])
    data['train_loader'] = DataLoader(TensorDataset(data['train']['x'], data['train']['y']), batch_size, shuffle=True)
    data['test_loader'] = DataLoader(TensorDataset(data['test']['x'], data['test']['y']), batch_size, shuffle=False)
    data['val_loader'] = DataLoader(TensorDataset(data['val']['x'], data['val']['y']), batch_size, shuffle=False)
    data['scaler'] = scaler
    return data

if __name__ == '__main__':
    os.chdir('../')
    config = argparse.Namespace()
    config.his_num = 12
    config.horizon = 12
    config.target_day = 3
    config.hidden_dim = 16
    config.batch_size = 32
    load_data(config, 'metr-la', 'metr-la'=='metr-la')
