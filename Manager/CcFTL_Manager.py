import logging
from copy import deepcopy
from collections import defaultdict
from DataPreprocess.DataLoader import load_data
from Function.process_result import process_test_res

from Function.metric import *
from Model.CcFTL_Model import *
from Function.aggregate import *

"""
仅供学习梯度反转层，不参与算法对比
"""
class Client:
    def __init__(self, args, city, client_id, client_data, model):
        self.args = args
        self.city = city
        self.model = model
        self.data = client_data
        self.client_id = client_id
        self.device = torch.device(f'cuda:{args.device}')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)

    def domain_label(self, batch_size):
        d_label = torch.zeros(batch_size, 4)  # 客户端的数量为四
        d_label = d_label.to(self.device)     # 移至加速计算设备
        d_label[:, self.client_id] = 1        # 对应的客户端为一
        return d_label

    def local_train(self, state_dict):
        if state_dict is not None:
            self.model.load_state_dict(state_dict)
        self.model.train()
        self.model = self.model.to(self.device)
        train_loader = self.data['train_loader']
        edge_index = self.data['edge_index']
        edge_attr = self.data['edge_attr']
        scaler = self.data['scaler']
        with torch.enable_grad():
            for epoch in range(self.args.client_train_epoch):
                num_samples = 0
                epoch_log = defaultdict(lambda: 0.0)
                for x, y in train_loader:
                    x = x.to(self.device)  # x = Tensor.Size([64, 12, 207, 2])
                    y = y.to(self.device)  # y = Tensor.Size([64, 12, 207, 1])
                    d_label = self.domain_label(x.shape[0])
                    x = x[..., 0:1]
                    input_data = {'x':x, 'y':y, 'edge_index':edge_index, 'edge_attr':edge_attr}
                    pred, domain_output = self.model(input_data)
                    reg_loss = nn.MSELoss()(pred, y)
                    adv_loss = nn.CrossEntropyLoss()(domain_output, d_label)
                    loss = reg_loss + adv_loss * self.args.trade_off
                    logging.info(f'loss: {loss}, reg_loss: {reg_loss}, adv_loss: {adv_loss}')
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    num_samples += x.shape[0]
                    metrics = unscaled_metrics(pred, y, scaler, name='train')
                    for k in metrics:
                        epoch_log[k] += metrics[k] * x.shape[0]
                for k in epoch_log:
                    epoch_log[k] /= num_samples
                print(epoch_log['train/mse'])

        # 收集客户端本地模型参数以及训练损失
        state_dict = deepcopy(self.model.state_dict())  # 必须深度复制
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        print(f"Client {self.client_id + 1} model train is complete!")
        return {'state_dict': state_dict, 'log': epoch_log}

    def local_eval(self, mode, state_dict):
        if state_dict is not None:
            self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model = self.model.to(self.device)
        data_loader = self.data[mode+'_loader']
        edge_index = self.data['edge_index']
        edge_attr = self.data['edge_attr']
        scaler = self.data['scaler']
        with torch.no_grad():
            num_samples = 0
            epoch_log = defaultdict(lambda: 0.0)
            for x, y in data_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                d_label = self.domain_label(x.shape[0])
                x = x[..., 0:1]
                input_data = {'x':x, 'y':y, 'edge_index':edge_index, 'edge_attr':edge_attr}
                pred, domain_output = self.model(input_data)
                reg_loss = nn.MSELoss()(pred, y)
                num_samples += x.shape[0]
                metrics = unscaled_metrics(pred, y, scaler, name=mode)
                epoch_log['{}/loss'.format(mode)] += reg_loss.detach() * x.shape[0]
                for k in metrics:
                    epoch_log[k] += metrics[k] * x.shape[0]
                for timestep in range(y.shape[1]):
                    metrics = unscaled_metrics(pred[:, timestep, :, :], y[:, timestep, :, :], scaler, name=mode)
                    epoch_log[f't_{timestep+1}_rmse_loss'] += metrics['{}/rmse'.format(mode)] * y.shape[0]
                    epoch_log[f't_{timestep+1}_mape_loss'] += metrics['{}/mape'.format(mode)] * y.shape[0]
                    epoch_log[f't_{timestep+1}_mae_loss'] += metrics['{}/mae'.format(mode)] * y.shape[0]
            for k in epoch_log:
                epoch_log[k] /= num_samples

        # 收集客户端本地的测试损失
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        return {'log': epoch_log}

class Server:
    def __init__(self, args):
        self.args = args
        self.model = CcFTL_Model(1, 64, 1, self.args.his_num, self.args.horizon)

    def setup_clients(self):
        all_clients = []
        his_num = self.args.his_num
        horizon = self.args.horizon
        batch_size = self.args.batch_size
        target_index = None
        for i, city in enumerate(self.args.data_list):
            # 判断是否为目标城市
            if city == self.args.target_city:
                target_flag = True
                target_index = i
            else:
                target_flag = False
            # 读取数据
            data = load_data(city, his_num, horizon, batch_size, target_flag)
            all_clients.append(Client(self.args, city, i, data, self.model))
        return all_clients, target_index

class CcFTL_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.device = torch.device(f'cuda:{args.device}')

        # 定义服务器和客户端
        self.server = Server(self.args)
        self.clients, self.target_idx = self.server.setup_clients()

    def client_execute(self, state_dict, mode):
        res_list = []
        for c in self.clients:  # 对所有客户端
            if mode == "train":
                res = c.local_train(state_dict)  # 训练模式
            elif mode == "test":
                res = c.local_eval(mode, state_dict)  # 测试模式
            else:
                res = c.local_eval(mode, state_dict)  # 验证模式
            res_list.append(res)
        return res_list  # 返回结果列表

    def train_step(self):
        wait = 0
        min_val_loss = float('inf')
        for epoch in range(self.args.communicate_round):
            print('-' * 20, f"Global_Epoch: {epoch + 1}", '-' * 20, sep='')
            # 每一轮的训练
            local_train_res = self.client_execute(deepcopy(self.server.model.state_dict()), mode="train")
            agg_local_train_result = aggregate_local_train_result(local_train_res)  # 聚合所有客户端上传的参数
            if agg_local_train_result['state_dict'] is not None:
                self.server.model.load_state_dict(agg_local_train_result['state_dict'])  # 服务器加载聚合后的参数
            log = agg_local_train_result['log']
            print(log)

            # 每一轮的验证
            print("every epoch val:")
            local_val_results = self.client_execute(deepcopy(self.server.model.state_dict()), mode="val")
            log = aggregate_local_logs([x['log'] for x in local_val_results])
            print('MSE:', log['val/mse'], 'RMSE:', log['val/rmse'], 'MAE:', log['val/mae'])

            # 早停机制
            if log['val/mae'] < min_val_loss:
                wait = 0
                model_path = 'CcFTL_model.pth'
                torch.save(self.server.model.state_dict(), model_path)  # 保存模型
                print(f"Val loss decrease from {min_val_loss:.4f} to {log['val/mae']:.4f}")
                print(f"CcFTL_model saving to {model_path}")
                min_val_loss = log['val/mae']
            else:
                wait += 1
                if wait > self.args.early_stop_patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            # 每一轮的测试
            print("every epoch test:")
            print(f"target city: {self.clients[self.target_idx].city}")
            log = self.clients[self.target_idx].local_eval("test", deepcopy(self.server.model.state_dict()))['log']
            print('MSE:', log['test/mse'], 'RMSE:', log['test/rmse'], 'MAE:', log['test/mae'])
            for timestep in range(1, self.args.horizon + 1):
                print(f"timestep_{timestep:02d}: "
                      f"RMSE: {log[f't_{timestep}_rmse_loss']:.2f}\t"
                      f"MAPE: {log[f't_{timestep}_mape_loss']:.2f}\t"
                      f"MAE: {log[f't_{timestep}_mae_loss']:.2f}", end='\n')

    def test_step(self):
        # 加载具有最小验证损失的模型
        self.server.model.load_state_dict(torch.load('CcFTL_model.pth'))

        # 最终测试
        print("Final test:")
        log = self.clients[self.target_idx].local_eval("test", deepcopy(self.server.model.state_dict()))['log']

        # 处理测试结果
        test_result = process_test_res(self.args.horizon, log)
        return test_result
