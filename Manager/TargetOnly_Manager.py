import argparse
from Function.metric import *
from collections import defaultdict
from Model.Classical.GWN import GWN
from Model.Classical.STGCN import *
from Model.Classical.DCRNN import DCRNN
from Model.Classical.GRU import GRUSeq2Seq
from DataPreprocess.DataLoader import load_data

"""
说明：仅使用目标城市的有限数据参与训练
"""
class TargetOnly_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.device = torch.device(f'cuda:{args.device}')

        # 加载数据
        self.data = load_data(args, args.target_city, True)
        num_nodes = self.data['adj_init'].shape[0]

        # 定义模型
        if args.model == 'GRU':
            self.model = GRUSeq2Seq(1, 32, 1)
        elif args.model == 'DCRNN':
            self.model = DCRNN(self.data['adj_init'], args.his_num, args.horizon, 2, 1, num_nodes, self.device)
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
            self.model = STGCNGraphConv(config, blocks, num_nodes)
        elif args.model == 'GWN':
            self.model = GWN(self.device, num_nodes)
        else:
            raise NotImplementedError()

        # 定义优化器
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)

    def train_epoch(self):
        self.model.train()
        self.model = self.model.to(self.device)
        scaler = self.data['scaler']
        train_loader = self.data['train_loader']
        edge_index = self.data['edge_index'].to(self.device)
        with torch.enable_grad():
            num_samples = 0
            epoch_log = defaultdict(lambda: 0.0)
            for x, y in train_loader:
                x = x.to(self.device)  # x = Tensor.Size([64, 12, 207, 2])
                y = y.to(self.device)  # y = Tensor.Size([64, 12, 207, 1])
                data = dict(x=x, y=y, edge_index=edge_index)
                y_hat = self.model(data)
                loss = nn.MSELoss()(y_hat, y)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                num_samples += x.shape[0]
                metrics = unscaled_metrics(y_hat, y, scaler, name='train')
                for k in metrics:
                    epoch_log[k] += metrics[k] * x.shape[0]
            for k in epoch_log:
                epoch_log[k] /= num_samples
            print(epoch_log['train/mse'])

        # 返回训练损失
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        return epoch_log

    def eval_epoch(self, mode):
        self.model.eval()
        self.model = self.model.to(self.device)
        scaler = self.data['scaler']
        data_loader = self.data[mode+'_loader']
        edge_index = self.data['edge_index'].to(self.device)
        with torch.no_grad():
            num_samples = 0
            epoch_log = defaultdict(lambda: 0.0)
            for x, y in data_loader:
                x, y = map(lambda x: x.to(self.device), [x, y])
                data = dict(x=x, y=y, edge_index=edge_index)
                y_hat = self.model(data)
                loss = nn.MSELoss()(y_hat, y)
                num_samples += x.shape[0]
                metrics = unscaled_metrics(y_hat, y, scaler, name=mode)
                epoch_log['{}/loss'.format(mode)] += loss.item() * x.shape[0]
                for k in metrics:
                    epoch_log[k] += metrics[k] * x.shape[0]
                for timestep in range(y.shape[1]):
                    metrics = unscaled_metrics(y_hat[:, timestep, :, :], y[:, timestep, :, :], scaler, name=mode)
                    epoch_log[f'timestep_{timestep + 1}_rmse_loss'] += metrics['{}/rmse'.format(mode)] * y.shape[0]
                    epoch_log[f'timestep_{timestep + 1}_mape_loss'] += metrics['{}/mape'.format(mode)] * y.shape[0]
                    epoch_log[f'timestep_{timestep + 1}_mae_loss'] += metrics['{}/mae'.format(mode)] * y.shape[0]
            for k in epoch_log:
                epoch_log[k] /= num_samples

        # 收集客户端本地的测试损失
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        return epoch_log

    def train_step(self):
        wait = 0
        min_val_loss = float('inf')
        for epoch in range(self.args.communicate_round * self.args.client_train_epoch):
            print('-' * 20, f"Epoch: {epoch + 1}", '-' * 20, sep='')
            # 每一轮的训练
            train_log = self.train_epoch()
            print(train_log)

            # 每一轮的验证
            print("every epoch val:")
            val_log = self.eval_epoch('val')
            print('MSE:', val_log['val/mse'], 'RMSE:', val_log['val/rmse'], 'MAE:', val_log['val/mae'])

            # 早停机制
            if val_log['val/mae'] < min_val_loss:
                wait = 0
                BestModel_path = f'./Weight/{self.args.target_city}/{self.args.model}_TargetOnly.pth'
                torch.save(self.model.state_dict(), BestModel_path)
                print(f"Val loss decrease from {min_val_loss:.4f} to {val_log['val/mae']:.4f}")
                print(f"BestModel saving to {BestModel_path}")
                min_val_loss = val_log['val/mae']
            else:
                wait += 1
                if  wait == self.args.early_stop_patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

            # 每一轮的测试
            print("every epoch test:")
            test_log = self.eval_epoch('test')
            print('MAE:', test_log['test/mae'], 'RMSE:', test_log['test/rmse'], 'MAPE:', test_log['test/mape'])
            for timestep in range(1, self.args.horizon + 1):
                print(f"timestep_{timestep:02d}: "
                      f"MAE: {test_log[f'timestep_{timestep}_mae_loss']:.2f}\t"
                      f"RMSE: {test_log[f'timestep_{timestep}_rmse_loss']:.2f}\t"
                      f"MAPE: {test_log[f'timestep_{timestep}_mape_loss']:.2%}", end='\n')

    def test_step(self):
        # 加载具有最小验证损失的模型
        self.model.load_state_dict(torch.load(f'./Weight/{self.args.target_city}/{self.args.model}_TargetOnly.pth'))

        # 最终测试
        test_log = self.eval_epoch('test')

        # 处理测试结果
        return test_log
