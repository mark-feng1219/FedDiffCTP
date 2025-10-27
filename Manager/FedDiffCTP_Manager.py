from copy import deepcopy
from collections import defaultdict
from torch.utils.data import DataLoader, TensorDataset

from Function.metric import *
from Model.CcFTL_Model import *
from Function.aggregate import *
from Model.Diffusion_Model import *
from DataPreprocess.DataLoader import load_data

class Client:
    def __init__(self, args, city, client_id, client_data, regressor):
        self.args = args
        self.city = city
        self.data = client_data
        self.client_id = client_id
        self.device = torch.device(f'cuda:{args.device}')
        self.regressor = regressor.to(self.device)        # 公共回归器
        self.generator = Diffusion(args)  # 公共生成器
        self.encoder = FeatureExtractor(1, args.hidden_dim, 1, self.args.his_num, self.args.horizon).to(self.device)
        if args.use_pretrained_diffusion:
            self.generator.model.load_state_dict(torch.load("../Data/Temp/NoisePredictor.pth"))
        self.enc_optimizer = torch.optim.Adam(self.encoder.parameters(), lr=args.lr)
        self.reg_optimizer = torch.optim.Adam(self.regressor.parameters(), lr=args.lr)
        self.gen_optimizer = torch.optim.Adam(self.generator.model.parameters(), lr=args.lr)

    def local_train(self, reg_state_dict, epoch):
        if epoch == 0:
            res = self.local_train_first(reg_state_dict)
        else:
            res = self.local_train_subsequently(reg_state_dict)
        return res

    def local_train_first(self, reg_state_dict):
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

        # 预测器网络更新
        with torch.enable_grad():
            for epoch in range(self.args.first_train_epoch):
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

        # 获取本地时空嵌入
        self.encoder.eval()
        with torch.no_grad():
            emb_real, tem_info = [], []
            for batch in train_loader:
                x, y = map(lambda x: x.to(self.device), batch)
                t = x[..., 1].permute(2, 0, 1)
                x = x[..., 0:1]
                input_data = {'x': x, 'y': y, 'edge_index': edge_index, 'edge_attr': edge_attr}
                feature = self.encoder(input_data)
                tem_info.append(t)
                emb_real.append(feature)
            tem_info = torch.cat(tem_info, dim=1)  # torch.Size([325, 41674, 12])
            emb_real = torch.cat(emb_real, dim=1)  # torch.Size([325, 41674, 2, 64])
            tem_info = torch.mean(tem_info, dim=0)
            emb_real = torch.mean(emb_real, dim=0)
            emb_loader = DataLoader(TensorDataset(tem_info, emb_real), batch_size=128, shuffle=True)

        # 生成器网络更新
        self.generator.train(emb_loader)
        logging.info('The generator have been trained...')

        # 上传公共生成器和公共回归器的模型参数 & 上传日志
        gen_state_dict = deepcopy(self.generator.model.state_dict())
        reg_state_dict = deepcopy(self.regressor.state_dict())
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        logging.info(f"Client {self.city} model train is complete!")
        return {'gen_state_dict': gen_state_dict, 'reg_state_dict': reg_state_dict, 'log': epoch_log, 'condition': tem_info}

    def local_train_subsequently(self, reg_state_dict):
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

        # 冻结参数
        for param in self.generator.model.parameters():  # 暂时冻结生成器网络参数
            param.requires_grad = False                  # 暂时冻结生成器网络参数

        # 预测器网络更新
        with torch.enable_grad():
            for epoch in range(self.args.client_train_epoch):
                num_samples = 0
                epoch_log = defaultdict(lambda: 0.0)
                for x, y in train_loader:
                    x = x.to(self.device)                   # x = torch.Size([64, 12, 207, 2])
                    y = y.to(self.device)                   # y = torch.Size([64, 12, 207, 1])
                    condition = x[..., 1].permute(2, 0, 1)  # 时间信息作为条件
                    x = x[..., 0:1]                         # 时空数据作为输入
                    input_data = {'x': x, 'y': y, 'edge_index': edge_index, 'edge_attr': edge_attr}
                    feature = self.encoder(input_data)                # 数据->编码器->特征
                    regression = self.regressor(input_data, feature)  # 特征->回归器->预测值
                    reg_loss = nn.MSELoss()(regression, y)            # 预测值和真实值的均方误差
                    feature = torch.mean(feature, dim=0)
                    condition = torch.mean(condition, dim=0)
                    emb_samples = self.generator.sample(condition, feature.shape[0])
                    emb_samples = emb_samples.detach()
                    dis_loss = nn.MSELoss()(emb_samples, feature)
                    loss = reg_loss + dis_loss * self.args.trade_off
                    # logging.info(f'reg_loss: {reg_loss}, dis_loss: {dis_loss}')
                    self.enc_optimizer.zero_grad()
                    self.reg_optimizer.zero_grad()
                    loss.backward()
                    self.enc_optimizer.step()
                    self.reg_optimizer.step()
                    num_samples += x.shape[0]
                    metrics = unscaled_metrics(regression, y, scaler, name='train')
                    for k in metrics:
                        epoch_log[k] += metrics[k] * x.shape[0]
                for k in epoch_log:
                    epoch_log[k] /= num_samples
                logging.info(f"MAE: {epoch_log['train/mae']}, RMSE: {epoch_log['train/rmse']}")

        # 生成器网络更新
        for param in self.generator.model.parameters():  # 取消冻结生成器网络参数
            param.requires_grad = True                   # 取消冻结生成器网络参数

        # 获取本地时空嵌入
        self.encoder.eval()
        with torch.no_grad():
            emb_real, tem_info = [], []
            for batch in train_loader:
                x, y = map(lambda x: x.to(self.device), batch)
                t = x[..., 1].permute(2, 0, 1)
                x = x[..., 0:1]
                input_data = {'x': x, 'y': y, 'edge_index': edge_index, 'edge_attr': edge_attr}
                feature = self.encoder(input_data)
                tem_info.append(t)
                emb_real.append(feature)
            tem_info = torch.cat(tem_info, dim=1)  # torch.Size([325, 41674, 12])
            emb_real = torch.cat(emb_real, dim=1)  # torch.Size([325, 41674, 2, 64])
            tem_info = torch.mean(tem_info, dim=0)
            emb_real = torch.mean(emb_real, dim=0)
            emb_loader = DataLoader(TensorDataset(tem_info, emb_real), batch_size=128, shuffle=True)

        # 训练生成器网络
        self.generator.train(emb_loader)
        logging.info('The generator have been trained...')

        # 上传公共生成器和公共回归器的模型参数 & 上传日志
        gen_state_dict = deepcopy(self.generator.model.state_dict())
        reg_state_dict = deepcopy(self.regressor.state_dict())
        epoch_log['num_sample'] = num_samples
        epoch_log = dict(**epoch_log)
        logging.info(f"Client {self.city} model train is complete!")
        return {'gen_state_dict': gen_state_dict, 'reg_state_dict': reg_state_dict, 'log': epoch_log, 'condition': tem_info}

    def local_eval(self, mode, reg_state_dict):
        # 接收服务器下发的模型参数
        if reg_state_dict is not None:
            self.regressor.load_state_dict(reg_state_dict)

        # 加载数据
        data_loader = self.data[mode+'_loader']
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
        self.regressor = DataRegressor(1, args.hidden_dim, 1)  # 公共回归器
        self.Discriminator = DomainDiscriminator(2 * args.hidden_dim, 128, self.city_num, True)
        self.client_generators = [Diffusion(args) for _ in range(len(args.data_list))]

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

    def receive_generator_model(self, gen_parameter_list):
        """ 接收客户端上传的生成模型参数 """
        for i, param in enumerate(gen_parameter_list):
            self.client_generators[i].model.load_state_dict(param)

    def generate_features(self, condition_list):
        """ 使用客户端的生成模型生成时空特征 """
        all_features = []
        real_labels = torch.empty(0, dtype=torch.long, device=self.device)  # 1代表目标域 & 0代表源域
        fake_labels = torch.empty(0, dtype=torch.long, device=self.device)  # 1代表目标域 & 0代表源域
        for idx, generator in enumerate(self.client_generators):
            # 领域标签 -- 源域和目标域
            if self.target_idx == idx:
                emb = generator.sample(condition_list[idx], 96)
                all_features.append(emb)
                real = torch.full((96,), 1, device=self.device)
                real_labels = torch.cat([real_labels, real])
                fake = torch.full((96,), 0, device=self.device)
                fake_labels = torch.cat([fake_labels, fake])
            else:
                emb = generator.sample(condition_list[idx], 32)
                all_features.append(emb)
                real = torch.full((32,), 0, device=self.device)
                real_labels = torch.cat([real_labels, real])
                fake = torch.full((32,), 1, device=self.device)
                fake_labels = torch.cat([fake_labels, fake])
        all_features = torch.cat(all_features, dim=0)
        return all_features, real_labels, fake_labels

class FedDiffCTP_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.device = torch.device(f'cuda:{args.device}')

        # 定义服务器和客户端
        self.server = Server(self.args)
        self.clients, self.target_idx = self.server.setup_clients()

    def client_execute(self, reg_state_dict, mode, epoch):
        res_list = []
        for c in self.clients:  # 对所有客户端
            if mode == "train":
                res = c.local_train(reg_state_dict, epoch)  # 训练模式
            elif mode == "test":
                res = c.local_eval(mode, reg_state_dict)  # 测试模式
            else:
                res = c.local_eval(mode, reg_state_dict)  # 验证模式
            res_list.append(res)
        return res_list

    def train_server_dann(self, condition_list, gen_parameter_list):
        # 服务器接收客户端上传的生成模型参数
        self.server.receive_generator_model(gen_parameter_list)

        # 定义优化器
        opt_dis = torch.optim.Adam(self.server.Discriminator.parameters(), lr=self.args.lr)
        opt_gen = torch.optim.Adam([{'params': g.model.parameters()} for g in self.server.client_generators], lr=self.args.lr)

        # 服务器进行领域对抗
        self.server.Discriminator.train()
        self.server.Discriminator = self.server.Discriminator.to(self.device)
        for epoch in range(self.args.server_train_epoch):
            # 1.更新判别器网络
            self.server.Discriminator.zero_grad()
            features, real_labels, fake_labels = self.server.generate_features(condition_list)  # 生成嵌入
            features = features.flatten(1, 2)
            domain_pred = self.server.Discriminator(features.detach())
            errD = nn.CrossEntropyLoss()(domain_pred, real_labels)
            errD.backward()
            opt_dis.step()

            # 2.更新生成器网络
            opt_gen.zero_grad()
            domain_pred = self.server.Discriminator(features)
            errG = nn.CrossEntropyLoss()(domain_pred, fake_labels)
            errG.backward()
            opt_gen.step()

    def distribute_model(self):
        """ 下发更新的生成模型给所有城市 """
        for idx, gen in enumerate(self.server.client_generators):      # 遍历所有生成模型参数
            params = deepcopy(gen.model.state_dict())                  # 深度拷贝生成模型参数
            self.clients[idx].generator.model.load_state_dict(params)  # 城市加载生成模型参数

    def train_step(self):
        wait = 0
        args = self.args
        min_val_loss = float('inf')
        target_city = self.clients[self.target_idx].city
        for epoch in range(self.args.communicate_round):
            print('-' * 20, f"Global_Epoch: {epoch + 1}", '-' * 20, sep='')
            # 每一轮的训练
            local_train_res = self.client_execute(deepcopy(self.server.regressor.state_dict()), "train", epoch)
            agg_regressor = aggregate_local_train_state_dicts([ltr['reg_state_dict'] for ltr in local_train_res])
            agg_log = aggregate_local_logs([ltr['log'] for ltr in local_train_res])
            self.server.regressor.load_state_dict(deepcopy(agg_regressor))
            self.train_server_dann([ltr['condition'] for ltr in local_train_res],
                                   [ltr['gen_state_dict'] for ltr in local_train_res])
            self.distribute_model()
            print(agg_log)

            # 每一轮的验证
            print("every epoch val:")
            val_log = self.clients[self.target_idx].local_eval("val", deepcopy(self.server.regressor.state_dict()))['log']
            print('MAE:', val_log['val/mae'], 'RMSE:', val_log['val/rmse'], 'MAPE:', val_log['val/mape'])

            # 早停机制
            if val_log['val/mae'] < min_val_loss:
                wait = 0
                enc_model_path = f'./Weight/{target_city}/DiT_enc_{args.hidden_dim}_{args.trade_off}_{args.target_day}.pth'
                reg_model_path = f'./Weight/{target_city}/DiT_reg_{args.hidden_dim}_{args.trade_off}_{args.target_day}.pth'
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
        enc_model_path = f'./Weight/{target_city}/DiT_enc_{self.args.hidden_dim}_{self.args.trade_off}_{self.args.target_day}.pth'
        reg_model_path = f'./Weight/{target_city}/DiT_reg_{self.args.hidden_dim}_{self.args.trade_off}_{self.args.target_day}.pth'
        self.clients[self.target_idx].encoder.load_state_dict(torch.load(enc_model_path))
        self.clients[self.target_idx].regressor.load_state_dict(torch.load(reg_model_path))

        # 最终测试
        print("Final test:")
        log = self.clients[self.target_idx].local_eval("test", None)['log']

        # 处理测试结果
        return log
