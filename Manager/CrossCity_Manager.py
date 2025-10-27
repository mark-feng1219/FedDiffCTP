import argparse
from copy import deepcopy
from collections import defaultdict

from Function.metric import *
from Function.aggregate import *
from Model.Classical.GWN import GWN
from Model.Classical.STGCN import *
from Model.Classical.DCRNN import DCRNN
from Model.Classical.GRU import GRUSeq2Seq
from DataPreprocess.DataLoader import load_data

"""
说明：联邦式训练 & 使用源城市和目标城市的数据
"""
class City:
    def __init__(self, args, city):
        self.args = args
        self.city = city
        if city == args.target_city:
            self.data = load_data(args, city, True)
        else:
            self.data = load_data(args, city, False)
        self.scaler = self.data['scaler']
        self.device = torch.device(f'cuda:{args.device}')
        node_num = self.data['adj_init'].shape[0]

        # 初始化本地模型
        if args.model == 'GRU':
            self.local_model = GRUSeq2Seq(1, 32, 1)
        elif args.model == 'DCRNN':
            self.local_model = DCRNN(self.data['adj_init'], args.his_num, args.horizon, 2, 1, node_num, self.device)
        elif args.model == 'STGCN':
            config = argparse.Namespace()
            config.Kt = 3
            config.Ks = 3
            config.droprate = 0.2
            config.stblock_num = 2
            config.act_func = 'glu'
            config.enable_bias = True
            config.n_his = args.his_num
            config.graph_conv_type = 'graph_conv'
            Ko = config.n_his - (config.Kt - 1) * 2 * config.stblock_num
            blocks = [[1]]
            for l in range(config.stblock_num):
                blocks.append([64, 16, 64])
            if Ko == 0:
                blocks.append([128])
            elif Ko > 0:
                blocks.append([128, 128])
            blocks.append([args.horizon])

            gso = calc_gso(self.data['adj_init'], 'sym_norm_lap')
            if config.graph_conv_type == 'cheb_graph_conv':
                gso = calc_chebynet_gso(gso)
            gso = gso.toarray()
            gso = gso.astype(dtype=np.float32)
            config.gso = torch.from_numpy(gso).to(self.device)
            self.local_model = STGCNGraphConv(config, blocks, node_num)
        elif args.model == 'GWN':
            self.local_model = GWN(self.device, node_num)
        else:
            raise NotImplementedError()

        # 定义优化器
        self.local_optimizer = torch.optim.Adam(self.local_model.parameters(), lr=args.lr)

    def receive_params(self, state_dict_to_load):
        """
        直接迁移相同大小的参数
        从头学习不同大小的参数
        """
        global_params = state_dict_to_load
        local_params = self.local_model.state_dict()
        with torch.no_grad():
            for p in local_params:
                if local_params[p].shape == global_params[p].shape:
                    local_params[p].copy_(global_params[p])
                else:
                    continue

    def local_train(self, state_dict_to_load):
        # 训练本地模型
        train_dataloader = self.data['train_loader']
        edge_index = self.data['edge_index'].to(self.device)
        self.receive_params(state_dict_to_load)
        self.local_model.to(self.device)
        self.local_model.train()
        with torch.enable_grad():
            for epoch in range(self.args.client_train_epoch):
                num_sample = 0
                epoch_log = defaultdict(lambda: 0.0)
                for x, y in train_dataloader:
                    x = x.to(self.device)  # x = Tensor.Size([64, 12, 207, 2])
                    y = y.to(self.device)  # y = Tensor.Size([64, 12, 207, 1])
                    data = dict(x=x, y=y, edge_index=edge_index)
                    y_hat = self.local_model(data)
                    loss = nn.MSELoss()(y_hat, y)
                    self.local_optimizer.zero_grad()
                    loss.backward()
                    self.local_optimizer.step()
                    num_sample += x.shape[0]
                    metrics = unscaled_metrics(y_hat, y, self.scaler, name='train')
                    for k in metrics:
                        epoch_log[k] += metrics[k] * x.shape[0]
                for key in epoch_log:
                    epoch_log[key] /= num_sample
                print(epoch_log['train/mse'])

        # 收集客户端本地模型参数以及训练损失
        state_dict = deepcopy(self.local_model.state_dict())  # 必须深度复制
        epoch_log['num_sample'] = num_sample
        epoch_log = dict(**epoch_log)
        print(f"Client {self.city} local_model train is complete!")
        return {'state_dict': state_dict, 'log': epoch_log}

    def local_eval(self, name, state_dict_to_load):
        dataloader = self.data[name + '_loader']
        edge_index = self.data['edge_index'].to(self.device)
        self.local_model.load_state_dict(state_dict_to_load)
        self.local_model.eval()
        with torch.no_grad():
            num_sample = 0
            epoch_log = defaultdict(lambda: 0.0)
            for x, y in dataloader:
                x = x.to(self.device)  # x = Tensor.Size([64, 12, 207, 2])
                y = y.to(self.device)  # y = Tensor.Size([64, 12, 207, 1])
                data = dict(x=x, y=y, edge_index=edge_index)
                y_hat = self.local_model(data)
                loss = nn.MSELoss()(y_hat, y)
                num_sample += x.shape[0]
                metrics = unscaled_metrics(y_hat, y, self.scaler, name)
                for k in metrics:
                    epoch_log[k] += metrics[k] * x.shape[0]
                for timestep in range(y.shape[1]):
                    metrics = unscaled_metrics(y_hat[:, timestep, :, :], y[:, timestep, :, :], self.scaler, name)
                    epoch_log[f'timestep_{timestep + 1}_rmse_loss'] += metrics['{}/rmse'.format(name)] * y.shape[0]
                    epoch_log[f'timestep_{timestep + 1}_mape_loss'] += metrics['{}/mape'.format(name)] * y.shape[0]
                    epoch_log[f'timestep_{timestep + 1}_mae_loss'] += metrics['{}/mae'.format(name)] * y.shape[0]
            for key in epoch_log:
                epoch_log[key] /= num_sample

        # 收集客户端本地的测试损失
        epoch_log['num_sample'] = num_sample
        epoch_log = dict(**epoch_log)
        return {'log': epoch_log}

class CrossCity_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.device = torch.device(f'cuda:{args.device}')

        # 加载数据
        self.data = load_data(args, args.target_city, True)
        num_nodes = self.data['adj_init'].shape[0]

        # 初始化全局模型
        if args.model == 'GRU':
            self.global_model = GRUSeq2Seq(1, 32, 1)
        elif args.model == 'DCRNN':
            self.global_model = DCRNN(self.data['adj_init'], args.his_num, args.horizon, 2, 1, num_nodes, self.device)
        elif args.model == 'STGCN':
            config = argparse.Namespace()
            config.Kt = 3
            config.Ks = 3
            config.droprate = 0.2
            config.stblock_num = 2
            config.act_func = 'glu'
            config.enable_bias = True
            config.n_his = args.his_num
            config.graph_conv_type = 'graph_conv'
            Ko = config.n_his - (config.Kt - 1) * 2 * config.stblock_num
            blocks = [[1]]
            for l in range(config.stblock_num):
                blocks.append([64, 16, 64])
            if Ko == 0:
                blocks.append([128])
            elif Ko > 0:
                blocks.append([128, 128])
            blocks.append([args.horizon])

            gso = calc_gso(self.data['adj_init'], 'sym_norm_lap')
            if config.graph_conv_type == 'cheb_graph_conv':
                gso = calc_chebynet_gso(gso)
            gso = gso.toarray()
            gso = gso.astype(dtype=np.float32)
            config.gso = torch.from_numpy(gso).to(self.device)
            self.global_model = STGCNGraphConv(config, blocks, num_nodes)
        elif args.model == 'GWN':
            self.global_model = GWN(self.device, num_nodes, 0.1)
        else:
            raise NotImplementedError()
        self.global_state_dict = deepcopy(self.global_model.state_dict())

        # 定义城市
        self.tgt_idx = args.data_list.index(args.target_city)
        self.cities = [City(args, city) for city in args.data_list]

    def city_local_execute(self, state_dict_to_load, mode):
        res_list = []
        for c in self.cities:
            if mode == "train":
                res = c.local_train(state_dict_to_load)
            else:
                res = c.local_eval(mode, state_dict_to_load)
            res_list.append(res)
        return res_list

    @staticmethod
    def aggregate_params(global_state_dict, local_train_results):
        local_state_dicts = [ltr['state_dict'] for ltr in local_train_results]
        all_equal = lambda lst: len(set(lst)) == 1
        agg_state_dict = OrderedDict()
        for name in local_state_dicts[0]:
            lst = [local_state_dicts[i][name].shape for i in range(len(local_state_dicts))]
            if all_equal(lst):
                agg_state_dict[name] = torch.zeros_like(local_state_dicts[0][name], dtype=torch.float)
                for state_dict in local_state_dicts:
                    agg_state_dict[name] += state_dict[name]
                agg_state_dict[name] /= len(local_state_dicts)
            else:
                idx = lst.index(global_state_dict[name].shape)
                agg_state_dict[name] = local_state_dicts[idx][name]
        return agg_state_dict

    def train_step(self):
        wait = 0
        min_val_loss = float('inf')
        for epoch in range(self.args.communicate_round):
            print('-' * 20, f"Global_Epoch: {epoch + 1}", '-' * 20, sep='')
            # 每一轮的训练
            local_train_results = self.city_local_execute(deepcopy(self.global_state_dict), mode="train")
            agg_state_dict = self.aggregate_params(deepcopy(self.global_state_dict), local_train_results)
            self.global_state_dict = agg_state_dict
            agg_local_log = aggregate_local_logs([ltr['log'] for ltr in local_train_results])
            log = agg_local_log
            print(log)

            # 每一轮的验证
            print("every epoch val:")
            val_log = self.cities[self.tgt_idx].local_eval('val', deepcopy(self.global_state_dict))['log']
            print('MSE:', val_log['val/mse'], 'RMSE:', val_log['val/rmse'], 'MAE:', val_log['val/mae'])

            # 早停机制
            if val_log['val/mae'] < min_val_loss:
                wait = 0
                BestModel_path = f'./Weight/{self.args.target_city}/{self.args.model}_CrossCity.pth'
                torch.save(self.global_model.state_dict(), BestModel_path)
                print(f"Val loss decrease from {min_val_loss:.4f} to {val_log['val/mae']:.4f}")
                print(f"BestModel saving to {BestModel_path}")
                min_val_loss = val_log['val/mae']
            else:
                wait += 1
                if wait == self.args.early_stop_patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            # 每一轮的测试
            print("every epoch test:")
            test_log = self.cities[self.tgt_idx].local_eval('test', deepcopy(self.global_state_dict))['log']
            print('MAE:', test_log['test/mae'], 'RMSE:', test_log['test/rmse'], 'MAPE:', test_log['test/mape'])
            for timestep in range(1, self.args.horizon + 1):
                print(f"timestep_{timestep:02d}: "
                      f"MAE: {test_log[f'timestep_{timestep}_mae_loss']:.2f}\t"
                      f"RMSE: {test_log[f'timestep_{timestep}_rmse_loss']:.2f}\t"
                      f"MAPE: {test_log[f'timestep_{timestep}_mape_loss']:.2f}", end='\n')

    def test_step(self):
        # 加载具有最小验证损失的模型
        self.global_model.load_state_dict(torch.load(f'./Weight/{self.args.target_city}/{self.args.model}_CrossCity.pth'))

        # 测试时使用MAE和RMSE评估指标!!!而且要对每个预测的时间步!!!
        print("Final test:")
        log = self.cities[self.tgt_idx].local_eval('test', deepcopy(self.global_state_dict))['log']

        # 处理测试结果
        return log
