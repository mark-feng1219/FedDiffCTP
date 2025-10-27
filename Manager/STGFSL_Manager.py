import time
import torch
import random
import argparse
import numpy as np
from tqdm import tqdm
from torch_geometric.data import Data, Dataset, DataLoader

from DataPreprocess.DataLoader import get_normalized_adj, process_data, StandardScaler
from Model.STGFSL.maml import STMAML

class traffic_dataset(Dataset):
    def __init__(self, data_args, task_args, device, stage='source', test_data='metr-la', add_target=True, target_days=3):
        super().__init__()
        self.device = device
        self.data_args = data_args
        self.task_args = task_args
        self.his_num = task_args['his_num']
        self.pred_num = task_args['pred_num']
        self.stage = stage
        self.add_target = add_target
        self.test_data = test_data
        self.target_days = target_days
        self.load_data(stage, test_data)
        if self.add_target:
            self.data_list = np.append(self.data_list, self.test_data)
        print("[INFO] Dataset init finished!")

    def load_data(self, stage, test_data):
        self.A_list, self.edge_index_list = {}, {}
        self.edge_attr_list, self.node_feature_list = {}, {}
        self.x_list, self.y_list = {}, {}
        self.means_list, self.stds_list = {}, {}

        data_keys = np.array(self.data_args['data_keys'])
        if stage == 'source':
            self.data_list = np.delete(data_keys, np.where(data_keys == test_data))
        elif stage == 'target' or stage == 'target_maml':
            self.data_list = np.array([test_data])
        elif stage == 'test':
            self.data_list = np.array([test_data])
        elif stage == 'dann':
            self.data_list = np.array([test_data])
        else:
            raise NotImplementedError('Error: Unsupported Stage')
        print("[INFO] {} dataset: {}".format(stage, self.data_list))

        day_stamp = 0
        if test_data == 'metr-la' or test_data == 'pems-bay':
            day_stamp = 288
        elif test_data == 'chengdu' or test_data == 'shenzhen':
            day_stamp = 144
        else:
            raise Exception("City Name Error")

        for dataset_name in self.data_list:
            A = np.load(f'./Data/{dataset_name}/matrix.npy')
            edge_index, edge_attr, node_feature = self.get_attr_func(f'./Data/{dataset_name}/matrix.npy')

            self.A_list[dataset_name] = torch.from_numpy(get_normalized_adj(A))  # (207, 207)
            self.edge_index_list[dataset_name] = edge_index                      # (2, 1722)
            self.edge_attr_list[dataset_name] = edge_attr
            self.node_feature_list[dataset_name] = node_feature

            X = np.load(f'./Data/{dataset_name}/dataset.npy')  # (34272, 207, 2)

            if stage == 'source' or stage == 'dann':  # 源阶段
                X = X                                 # 赋予其完整数据
                x_inputs, y_outputs = process_data(X, self.his_num, self.pred_num)
                scaler = StandardScaler(mean=x_inputs.mean(), std=x_inputs.std())
                x_inputs = scaler.transform(x_inputs)
            elif stage == 'target' or stage == 'target_maml':
                X = X[:day_stamp * self.target_days]
                x_inputs, y_outputs = process_data(X, self.his_num, self.pred_num)
                scaler = StandardScaler(mean=x_inputs.mean(), std=x_inputs.std())
                x_inputs = scaler.transform(x_inputs)
            elif stage == 'test':
                train_data = X[:day_stamp * self.target_days]
                train_x, train_y = process_data(train_data, self.his_num, self.pred_num)
                self.scaler = StandardScaler(mean=train_x.mean(), std=train_x.std())
                test_data = X[int(len(X) * 0.8):]
                x_inputs, y_outputs = process_data(test_data, self.his_num, self.pred_num)
                x_inputs = self.scaler.transform(x_inputs)
            else:
                raise NotImplementedError('Error: Unsupported Stage')

            self.x_list[dataset_name] = x_inputs.permute(0, 2, 1, 3)
            self.y_list[dataset_name] = y_outputs.permute(0, 2, 1, 3)[..., 0]

        if stage == 'source' and self.add_target:
            A = np.load(f'./Data/{test_data}/matrix.npy')
            edge_index, edge_attr, node_feature = self.get_attr_func(f'./Data/{test_data}/matrix.npy')

            self.A_list[test_data] = torch.from_numpy(get_normalized_adj(A))
            self.edge_index_list[test_data] = edge_index
            self.edge_attr_list[test_data] = edge_attr
            self.node_feature_list[test_data] = node_feature

            X = np.load(f'./Data/{test_data}/dataset.npy')
            X = X[:day_stamp * self.target_days]
            x_inputs, y_outputs = process_data(X, self.his_num, self.pred_num)
            scaler = StandardScaler(mean=x_inputs.mean(), std=x_inputs.std())
            x_inputs = scaler.transform(x_inputs)

            self.x_list[test_data] = x_inputs.permute(0, 2, 1, 3)
            self.y_list[test_data] = y_outputs.permute(0, 2, 1, 3)[..., 0]

    def get_attr_func(self, matrix_path, edge_feature_matrix_path=None, node_feature_path=None):
        a, b = [], []
        edge_attr = []
        node_feature = None
        matrix = np.load(matrix_path)
        # edge_feature_matrix = np.load(edge_feature_matrix_path)
        # node_feature = np.load(node_feature_path)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if (matrix[i][j] > 0):
                    a.append(i)
                    b.append(j)
        edge = [a, b]
        edge_index = torch.tensor(edge, dtype=torch.long)

        return edge_index, edge_attr, node_feature

    def get_edge_feature(self, edge_index, x_data):
        pass

    def __getitem__(self, index):
        if self.stage == 'source':
            select_dataset = random.choice(self.data_list)
            batch_size = self.task_args['batch_size']
            permutation = torch.randperm(self.x_list[select_dataset].shape[0])
            indices = permutation[0: batch_size]
            x_data = self.x_list[select_dataset][indices]
            y_data = self.y_list[select_dataset][indices]

        elif self.stage == 'target_maml':
            select_dataset = self.data_list[0]
            batch_size = self.task_args['batch_size']
            permutation = torch.randperm(self.x_list[select_dataset].shape[0])
            indices = permutation[0: batch_size]
            x_data = self.x_list[select_dataset][indices]
            y_data = self.y_list[select_dataset][indices]

        else:
            select_dataset = self.data_list[0]
            x_data = self.x_list[select_dataset][index: index + 1]
            y_data = self.y_list[select_dataset][index: index + 1]

        node_num = self.A_list[select_dataset].shape[0]
        data_i = Data(node_num=node_num, x=x_data, y=y_data)
        data_i.edge_index = self.edge_index_list[select_dataset]
        data_i.data_name = select_dataset
        A_wave = self.A_list[select_dataset]
        return data_i, A_wave

    def get_maml_task_batch(self, task_num):
        spt_task_data, qry_task_data = [], []      # spt用于训练模型
        spt_task_A_wave, qry_task_A_wave = [], []  # qry用于验证模型

        select_dataset = random.choice(self.data_list)
        batch_size = self.task_args['batch_size']

        for i in range(task_num * 2):
            permutation = torch.randperm(self.x_list[select_dataset].shape[0])
            indices = permutation[0: batch_size]
            x_data = self.x_list[select_dataset][indices]
            y_data = self.y_list[select_dataset][indices]
            node_num = self.A_list[select_dataset].shape[0]
            data_i = Data(node_num=node_num, x=x_data, y=y_data)
            data_i.edge_index = self.edge_index_list[select_dataset]
            # data_i.edge_attr = self.edge_attr_list[select_dataset]
            # data_i.node_feature = self.node_feature_list[select_dataset]
            data_i.data_name = select_dataset
            A_wave = self.A_list[select_dataset].float()

            if i % 2 == 0:
                spt_task_data.append(data_i.to(self.device))
                spt_task_A_wave.append(A_wave.to(self.device))
            else:
                qry_task_data.append(data_i.to(self.device))
                qry_task_A_wave.append(A_wave.to(self.device))

        return spt_task_data, spt_task_A_wave, qry_task_data, qry_task_A_wave

    def __len__(self):
        if self.stage == 'source':
            print("[random permutation] length is decided by training epochs")
            return 100000000
        else:
            data_length = self.x_list[self.data_list[0]].shape[0]
            return data_length

"""
https://github.com/RobinLu1209/ST-GFSL/blob/main/main.py
"""
class STGFSL_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.device = torch.device(f'cuda:{args.device}')

        # 数据参数
        data_args = argparse.Namespace()
        data_args.data_keys = ['metr-la', 'pems-bay', 'shenzhen', 'chengdu']
        data_args = data_args.__dict__

        # 任务参数
        task_args = argparse.Namespace()
        task_args.his_num = args.his_num
        task_args.pred_num = args.horizon
        task_args.batch_size = 5
        task_args.test_batch_size = 128
        task_args.task_num = 2
        self.task_args = task_args = task_args.__dict__

        # 模型参数
        model_args = argparse.Namespace()
        model_args.node_feature_dim = 2
        model_args.edge_feature_dim = 4
        model_args.message_dim = 2
        model_args.hidden_dim = 16
        model_args.output_dim = 1
        model_args.meta_dim = 16
        model_args.update_lr = 0.01
        model_args.meta_lr = 0.01
        model_args.loss_lambda = 1.5
        model_args.update_step = 5
        model_args.update_step_test = 10
        model_args.tp = True
        model_args.sp = True
        self.model_args = model_args = model_args.__dict__

        # 定义模型
        self.model = STMAML(data_args, task_args, model_args, model='GRU').to(self.device)

        # 定义优化器
        source_lr = 1e-2
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=source_lr)

        # 定义数据
        self.source_dataset = traffic_dataset(data_args, task_args, self.device, "source", test_data=args.target_city)
        self.target_dataset = traffic_dataset(data_args, task_args, self.device, "target", test_data=args.target_city, target_days=args.target_day)
        self.test_dataset = traffic_dataset(data_args, task_args, self.device, "test", test_data=args.target_city)

    def train_step(self):
        source_epochs = 200
        for epoch in tqdm(range(source_epochs)):
            # Meta-Train
            start_time = time.time()
            spt_task_data, spt_task_A, qry_task_data, qry_task_A = self.source_dataset.get_maml_task_batch(self.task_args['task_num'])
            loss = self.model.meta_train_revise(spt_task_data, spt_task_A, qry_task_data, qry_task_A, self.device)

            end_time = time.time()
            if epoch % 20 == 0:
                print(f"[Source Train] epoch #{epoch + 1}/{source_epochs}: "
                      f"loss is {loss}, training time is {end_time - start_time}")

        print("Source dataset meta-train finish.")

    def test_step(self):
        target_epochs = 120
        target_dataloader = DataLoader(self.target_dataset, batch_size=self.task_args['batch_size'], shuffle=True)
        test_dataloader = DataLoader(self.test_dataset, batch_size=self.task_args['test_batch_size'], shuffle=False)
        res = self.model.finetuning(target_dataloader, test_dataloader, target_epochs, self.device)
        print(res['MAE'])
        print(res['RMSE'])
        print(res['MAPE'])

        # 输出结果
        test_result = {"test/mae": np.mean(res['MAE']),
                       "test/rmse": np.mean(res['RMSE']),
                       "test/mape": np.mean(res['MAPE'])}
        for step in range(1, self.args.horizon + 1):
            test_result[f'timestep_{step}_mae_loss'] = res['MAE'][step - 1]
            test_result[f'timestep_{step}_rmse_loss'] = res['RMSE'][step - 1]
            test_result[f'timestep_{step}_mape_loss'] = res['MAPE'][step - 1]
        return test_result
