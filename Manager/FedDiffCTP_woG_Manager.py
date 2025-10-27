import logging
from copy import deepcopy
from collections import defaultdict

from Function.metric import *
from Model.CcFTL_Model import *
from Function.aggregate import *
from DataPreprocess.DataLoader import load_data

class Client:
    def __init__(self, args, city, client_id, client_data, regressor):
        self.args = args
        self.city = city
        self.data = client_data
        self.client_id = client_id
        self.regressor = regressor
        self.encoder = FeatureExtractor_1(1, args.hidden_dim, 1, self.args.his_num, self.args.horizon)
        self.device = torch.device(f'cuda:{args.device}')
        self.enc_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.lr)
        self.reg_optimizer = torch.optim.Adam(self.regressor.parameters(), lr=args.lr)

    def local_train(self, reg_state_dict):
        # 接收服务器下发的模型参数
        if reg_state_dict is not None:
            self.regressor.load_state_dict(reg_state_dict)
        self.encoder.train()
        self.regressor.train()
        self.encoder = self.encoder.to(self.device)
        self.regressor = self.regressor.to(self.device)

        # 加载数据
        train_loader = self.data['train_loader']
        edge_index = self.data['edge_index']
        edge_attr = self.data['edge_attr']
        scaler = self.data['scaler']

        # 网络更新
        with torch.enable_grad():
            for epoch in range(self.args.client_train_epoch):
                num_samples = 0
                epoch_log = defaultdict(lambda: 0.0)
                for x, y in train_loader:
                    x = x.to(self.device)  # x = torch.Size([64, 12, 207, 2])
                    y = y.to(self.device)  # y = torch.Size([64, 12, 207, 1])
                    x = x[..., 0:1]        # 时空数据作为输入
                    input_data = {'x': x, 'y': y, 'edge_index': edge_index, 'edge_attr': edge_attr}
                    feature = self.encoder(input_data)                # 数据->编码器->特征
                    regression = self.regressor(input_data, feature)  # 特征->回归器->预测值
                    reg_loss = nn.MSELoss()(regression, y)            # 预测值和真实值的均方误差
                    self.enc_optimizer.zero_grad()
                    self.reg_optimizer.zero_grad()
                    reg_loss.backward()
                    self.enc_optimizer.step()
                    self.reg_optimizer.step()
                    num_samples += x.shape[0]
                    metrics = unscaled_metrics(regression, y, scaler, name='train')
                    for k in metrics:
                        epoch_log[k] += metrics[k] * x.shape[0]
                for k in epoch_log:
                    epoch_log[k] /= num_samples
                logging.info(f"MAE: {epoch_log['train/mae']}, RMSE: {epoch_log['train/rmse']}")

        # 上传日志
        reg_state_dict = deepcopy(self.regressor.state_dict())
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        logging.info(f"Client {self.city} model train is complete!")
        return {'reg_state_dict': reg_state_dict, 'log': epoch_log}

    def local_eval(self, mode, reg_state_dict):
        # 接收服务器下发的模型参数
        if reg_state_dict is not None:
            self.regressor.load_state_dict(reg_state_dict)

        # 加载数据
        data_loader = self.data[mode + '_loader']
        edge_index = self.data['edge_index']
        edge_attr = self.data['edge_attr']
        scaler = self.data['scaler']

        # 测试模型
        self.encoder.eval()
        self.regressor.eval()
        with torch.no_grad():
            num_samples = 0
            epoch_log = defaultdict(lambda: 0.0)
            for x, y in data_loader:
                x = x.to(self.device)
                y = y.to(self.device)
                x = x[..., 0:1]
                input_data = {'x': x, 'y': y, 'edge_index': edge_index, 'edge_attr': edge_attr}
                feature = self.encoder(input_data)
                regression = self.regressor(input_data, feature)
                reg_loss = nn.MSELoss()(regression, y)
                num_samples += x.shape[0]
                metrics = unscaled_metrics(regression, y, scaler, name=mode)
                epoch_log['{}/loss'.format(mode)] += reg_loss.item() * x.shape[0]
                for k in metrics:
                    epoch_log[k] += metrics[k] * x.shape[0]
                for timestep in range(y.shape[1]):
                    metrics = unscaled_metrics(regression[:, timestep, :, :], y[:, timestep, :, :], scaler, name=mode)
                    epoch_log[f'timestep_{timestep + 1}_rmse_loss'] += metrics['{}/rmse'.format(mode)] * x.shape[0]
                    epoch_log[f'timestep_{timestep + 1}_mape_loss'] += metrics['{}/mape'.format(mode)] * x.shape[0]
                    epoch_log[f'timestep_{timestep + 1}_mae_loss'] += metrics['{}/mae'.format(mode)] * x.shape[0]
            for k in epoch_log:
                epoch_log[k] /= num_samples

        # 收集客户端本地的测试损失
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        return {'log': epoch_log}

class Server:
    def __init__(self, args):
        self.args = args
        self.target_idx = None
        self.city_num = len(args.data_list)
        self.device = torch.device(f'cuda:{args.device}')
        self.regressor = DataRegressor_1(1, args.hidden_dim, 1)

    def setup_clients(self):
        """ 设置客户端 """
        all_clients = []
        target_index = None
        for i, city in enumerate(self.args.data_list):
            # 判断是否为目标城市
            if city == self.args.target_city:
                target_flag = True
                target_index = i
            else:
                target_flag = False
            # 读取数据
            data = load_data(self.args, city, target_flag)
            all_clients.append(Client(self.args, city, i, data, self.regressor))
        self.target_idx = target_index
        return all_clients, target_index

class FedDiffCTP_woG_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.device = torch.device(f'cuda:{args.device}')

        # 定义服务器和客户端
        self.server = Server(self.args)
        self.clients, self.target_idx = self.server.setup_clients()

    def client_execute(self, reg_state_dict, mode):
        res_list = []
        for c in self.clients:  # 对所有客户端
            if mode == "train":
                res = c.local_train(reg_state_dict)  # 训练模式
            elif mode == "test":
                res = c.local_eval(mode, reg_state_dict)  # 测试模式
            else:
                res = c.local_eval(mode, reg_state_dict)  # 验证模式
            res_list.append(res)
        return res_list

    def train_step(self):
        wait = 0
        args = self.args
        min_val_loss = float('inf')
        target_city = self.clients[self.target_idx].city
        for epoch in range(self.args.communicate_round):
            print('-' * 20, f"Global_Epoch: {epoch + 1}", '-' * 20, sep='')
            # 每一轮的训练
            local_train_res = self.client_execute(deepcopy(self.server.regressor.state_dict()), "train")
            agg_regressor = aggregate_local_train_state_dicts([ltr['reg_state_dict'] for ltr in local_train_res])
            agg_log = aggregate_local_logs([ltr['log'] for ltr in local_train_res])
            self.server.regressor.load_state_dict(deepcopy(agg_regressor))
            print(agg_log)

            # 每一轮的验证
            print("every epoch val:")
            val_log = self.clients[self.target_idx].local_eval("val", deepcopy(self.server.regressor.state_dict()))['log']
            print('MAE:', val_log['val/mae'], 'RMSE:', val_log['val/rmse'], 'MAPE:', val_log['val/mape'])

            # 早停机制
            if val_log['val/mae'] < min_val_loss:
                wait = 0
                enc_model_path = f'./Weight/{target_city}/woG_DiT_enc_{args.hidden_dim}_{args.trade_off}.pth'
                reg_model_path = f'./Weight/{target_city}/woG_DiT_reg_{args.hidden_dim}_{args.trade_off}.pth'
                torch.save(self.clients[self.target_idx].encoder.state_dict(), enc_model_path)    # 保存模型
                torch.save(self.clients[self.target_idx].regressor.state_dict(), reg_model_path)  # 保存模型
                print(f"Val loss decrease from {min_val_loss:.4f} to {val_log['val/mae']:.4f}")
                print(f"enc_model saving to {enc_model_path}, reg_model saving to {reg_model_path}")
                min_val_loss = val_log['val/mae']
            else:
                wait += 1
                if wait == self.args.early_stop_patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            # 每一轮的测试
            print("every epoch test:")
            print(f"target city: {self.clients[self.target_idx].city}")
            log = self.clients[self.target_idx].local_eval("test", deepcopy(self.server.regressor.state_dict()))['log']
            print('MAE:', log['test/mae'], 'RMSE:', log['test/rmse'], 'MAPE:', log['test/mape'])
            for timestep in range(1, self.args.horizon + 1):
                print(f"timestep_{timestep:02d}: "
                      f"MAE: {log[f'timestep_{timestep}_mae_loss']:.2f}\t"
                      f"RMSE: {log[f'timestep_{timestep}_rmse_loss']:.2f}\t"
                      f"MAPE: {log[f'timestep_{timestep}_mape_loss']:.2%}", end='\n')

    def test_step(self):
        # 加载具有最小验证损失的模型
        target_city = self.clients[self.target_idx].city
        enc_model_path = f'./Weight/{target_city}/woG_DiT_enc_{self.args.hidden_dim}_{self.args.trade_off}.pth'
        reg_model_path = f'./Weight/{target_city}/woG_DiT_reg_{self.args.hidden_dim}_{self.args.trade_off}.pth'
        self.clients[self.target_idx].encoder.load_state_dict(torch.load(enc_model_path))
        self.clients[self.target_idx].regressor.load_state_dict(torch.load(reg_model_path))

        # 最终测试
        log = self.clients[self.target_idx].local_eval("test", None)['log']
        return log
