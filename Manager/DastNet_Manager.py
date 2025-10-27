import argparse
import os, torch
import copy, time
import numpy as np
from torch import optim
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from DataPreprocess.DataLoader import load_data

from Model.DastNet.data import MyDataLoader
from Model.DastNet.funcs import masked_loss
from Model.DastNet.vec import generate_vector
from Model.DastNet.model import Domain_classifier_DG, DASTNet

city01 = 'chengdu'
city02 = 'metr-la'
city03 = 'pems-bay'
city04 = 'shenzhen'

"""
https://github.com/YihongT/DASTNet/blob/master/main.py
"""
class DastNet_Manager:
    def __init__(self, config):
        # 模型参数
        args = argparse.Namespace()
        args.dataset = config.target_city
        args.seed = 0
        args.division_seed = 0
        args.model = 'DASTNet'
        args.labelrate = 23
        args.patience = 200
        args.hidden_dim = 64
        args.vec_dim = 64
        args.enc_dim = 64
        args.walk_length = 8
        args.num_walks = 200
        args.theta = 1
        args.p = 1
        args.q = 1
        args.learning_rate = 1e-4
        args.epoch = 10
        args.device = config.device
        args.target_day = config.target_day
        args.batch_size = config.batch_size
        args.seq_len = config.his_num
        args.pre_len = config.horizon
        args.split_ratio = 0.7
        args.alpha = 0.1
        args.beta = 0.2
        args.normalize = True
        args.val = False
        args.test = False
        args.train = False
        args.etype = "gin"

        # 定义设备
        self.args = args
        self.device = device = torch.device(f'cuda:{args.device}')

        # 加载数据
        self.data = dict()
        args.his_num = args.seq_len
        args.horizon = args.pre_len
        self.data[city01] = load_data(args, city01, city01==args.dataset)
        self.data[city02] = load_data(args, city02, city02==args.dataset)
        self.data[city03] = load_data(args, city03, city03==args.dataset)
        self.data[city04] = load_data(args, city04, city04==args.dataset)
        self.adj_city01 = self.data[city01]['adj_init']
        self.adj_city02 = self.data[city02]['adj_init']
        self.adj_city03 = self.data[city03]['adj_init']
        self.adj_city04 = self.data[city04]['adj_init']
        self.vec_city01, self.vec_city02 = None, None
        self.vec_city03, self.vec_city04 = None, None

        # 嵌入路径
        self.city01_emb_path = f'./Data/DastNet/embeddings/node2vec/city01/{args.vec_dim}_vecdim.pkl'
        self.city02_emb_path = f'./Data/DastNet/embeddings/node2vec/city02/{args.vec_dim}_vecdim.pkl'
        self.city03_emb_path = f'./Data/DastNet/embeddings/node2vec/city03/{args.vec_dim}_vecdim.pkl'
        self.city04_emb_path = f'./Data/DastNet/embeddings/node2vec/city04/{args.vec_dim}_vecdim.pkl'

        # 加载嵌入
        if os.path.exists(self.city01_emb_path):
            print(f'Loading chengdu embedding...')
            self.vec_city01 = torch.load(self.city01_emb_path, map_location='cpu')
            self.vec_city01 = self.vec_city01.to(device)
        else:
            print(f'Generating chengdu embedding...')
            args.dataset = 'chengdu'
            self.vec_city01, _ = generate_vector(args, self.adj_city01)
            self.vec_city01 = self.vec_city01.to(device)
            print(f'Saving chengdu embedding...')
            torch.save(self.vec_city01.cpu(), self.city01_emb_path)

        if os.path.exists(self.city02_emb_path):
            print(f'Loading metr-la embedding...')
            self.vec_city02 = torch.load(self.city02_emb_path, map_location='cpu')
            self.vec_city02 = self.vec_city02.to(device)
        else:
            print(f'Generating metr-la embedding...')
            args.dataset = 'metr-la'
            self.vec_city02, _ = generate_vector(args, self.adj_city02)
            self.vec_city02 = self.vec_city02.to(device)
            print(f'Saving metr-la embedding...')
            torch.save(self.vec_city02.cpu(), self.city02_emb_path)

        if os.path.exists(self.city03_emb_path):
            print(f'Loading pems-bay embedding...')
            self.vec_city03 = torch.load(self.city03_emb_path, map_location='cpu')
            self.vec_city03 = self.vec_city03.to(device)
        else:
            print(f'Generating pems-bay embedding...')
            args.dataset = 'pems-bay'
            self.vec_city03, _ = generate_vector(args, self.adj_city03)
            self.vec_city03 = self.vec_city03.to(device)
            print(f'Saving pems-bay embedding...')
            torch.save(self.vec_city03.cpu(), self.city03_emb_path)

        if os.path.exists(self.city04_emb_path):
            print(f'Loading shenzhen embedding...')
            self.vec_city04 = torch.load(self.city04_emb_path, map_location='cpu')
            self.vec_city04 = self.vec_city04.to(device)
        else:
            print(f'Generating shenzhen embedding...')
            args.dataset = 'shenzhen'
            self.vec_city04, _ = generate_vector(args, self.adj_city04)
            self.vec_city04 = self.vec_city04.to(device)
            print(f'Saving shenzhen embedding...')
            torch.save(self.vec_city04.cpu(), self.city04_emb_path)

        # 定义模型和损失函数
        self.domain_criterion = torch.nn.NLLLoss()
        self.domain_classifier = Domain_classifier_DG(num_class=4, encode_dim=self.args.enc_dim)
        self.domain_classifier = self.domain_classifier.to(device)

        # numpy -> tensor
        self.adj_city01 = torch.tensor(self.data[city01]['adj_init']).to(device)
        self.adj_city02 = torch.tensor(self.data[city02]['adj_init']).to(device)
        self.adj_city03 = torch.tensor(self.data[city03]['adj_init']).to(device)
        self.adj_city04 = torch.tensor(self.data[city04]['adj_init']).to(device)

    def train(self, dur, model, optimizer, scaler, total_step, start_step, train_dataloader, test_dataloader, val_dataloader):
        # 加载参数
        args = self.args
        device = self.device

        # 原始代码
        t0 = time.time()
        train_mae, val_mae, train_rmse, val_rmse, train_acc = list(), list(), list(), list(), list()
        train_correct = 0

        model.train()                       # 切换训练模式
        if self.type == 'pretrain':         # 切换训练模式
            self.domain_classifier.train()  # 切换训练模式

        for i, (feat, label) in enumerate(train_dataloader.get_iterator()):
            Reverse = False
            if i > 0:
                if train_acc[-1] > 0.333333:
                    Reverse = True
            p = float(i + start_step) / total_step
            constant = 2. / (1. + np.exp(-10 * p)) - 1

            feat = torch.FloatTensor(feat).to(device)
            label = torch.FloatTensor(label).to(device)
            if torch.sum(scaler.inverse_transform(label)) <= 0.001:
                continue

            optimizer.zero_grad()
            if args.model not in ['DCRNN', 'STGCN', 'HA']:
                if self.type == 'pretrain':
                    pred, shared_city01_feat, shared_city02_feat, shared_city03_feat, shared_city04_feat = model(self.vec_city01, self.vec_city02, self.vec_city03, self.vec_city04, feat, False)
                elif self.type == 'fine-tune':
                    pred = model(self.vec_city01, self.vec_city02, self.vec_city03, self.vec_city04, feat, False)

                pred = pred.transpose(1, 2).reshape((-1, feat.size(2)))
                label = label.reshape((-1, label.size(2)))

                if self.type == 'pretrain':
                    city01_pred = self.domain_classifier(shared_city01_feat, constant, Reverse)
                    city02_pred = self.domain_classifier(shared_city02_feat, constant, Reverse)
                    city03_pred = self.domain_classifier(shared_city03_feat, constant, Reverse)
                    city04_pred = self.domain_classifier(shared_city04_feat, constant, Reverse)

                    city01_label = 0 * torch.ones(city01_pred.shape[0]).long().to(device)
                    city02_label = 1 * torch.ones(city02_pred.shape[0]).long().to(device)
                    city03_label = 2 * torch.ones(city03_pred.shape[0]).long().to(device)
                    city04_label = 3 * torch.ones(city04_pred.shape[0]).long().to(device)

                    city01_pred_label = city01_pred.max(1, keepdim=True)[1]
                    city01_correct = city01_pred_label.eq(city01_label.view_as(city01_pred_label)).sum()
                    city02_pred_label = city02_pred.max(1, keepdim=True)[1]
                    city02_correct = city02_pred_label.eq(city02_label.view_as(city02_pred_label)).sum()
                    city03_pred_label = city03_pred.max(1, keepdim=True)[1]
                    city03_correct = city03_pred_label.eq(city03_label.view_as(city03_pred_label)).sum()
                    city04_pred_label = city04_pred.max(1, keepdim=True)[1]
                    city04_correct = city04_pred_label.eq(city04_label.view_as(city04_pred_label)).sum()

                    city01_loss = self.domain_criterion(city01_pred, city01_label)
                    city02_loss = self.domain_criterion(city02_pred, city02_label)
                    city03_loss = self.domain_criterion(city03_pred, city03_label)
                    city04_loss = self.domain_criterion(city04_pred, city04_label)

                    domain_loss = city01_loss + city02_loss + city03_loss + city04_loss

            if self.type == 'pretrain':
                train_correct = city01_correct + city02_correct + city03_correct + city04_correct

            mae_train, rmse_train, mape_train = masked_loss(scaler.inverse_transform(pred), scaler.inverse_transform(label))

            if self.type == 'pretrain':  # 预训练阶段
                loss = mae_train + args.beta * (args.theta * domain_loss)  # 加入领域损失
            elif self.type == 'fine-tune':
                loss = mae_train

            loss.backward()
            optimizer.step()

            train_mae.append(mae_train.item())
            train_rmse.append(rmse_train.item())

            if self.type == 'pretrain':
                train_acc.append(train_correct.item() / 855)
            elif self.type == 'fine-tune':
                train_acc.append(0)

        if self.type == 'pretrain':        # 切换评估模式
            self.domain_classifier.eval()  # 切换评估模式
        model.eval()                       # 切换评估模式

        for i, (feat, label) in enumerate(val_dataloader.get_iterator()):  # 验证阶段
            feat = torch.FloatTensor(feat).to(device)
            label = torch.FloatTensor(label).to(device)
            if torch.sum(scaler.inverse_transform(label)) <= 0.001:
                continue
            pred = model(self.vec_city01, self.vec_city02, self.vec_city03, self.vec_city04, feat, True)
            pred = pred.transpose(1, 2).reshape((-1, feat.size(2)))
            label = label.reshape((-1, label.size(2)))
            mae_val, rmse_val, mape_val = masked_loss(scaler.inverse_transform(pred), scaler.inverse_transform(label))
            val_mae.append(mae_val.item())
            val_rmse.append(rmse_val.item())

        test_mae, test_rmse, test_mape = self.test(model, scaler, test_dataloader)  # 测试阶段
        dur.append(time.time() - t0)
        return np.mean(train_mae), np.mean(train_rmse), np.mean(val_mae), np.mean(
            val_rmse), test_mae, test_rmse, test_mape, np.mean(train_acc)

    def test(self, model, scaler, test_dataloader):
        # 加载参数
        device = self.device

        # 原始代码
        if self.type == 'pretrain':
            self.domain_classifier.eval()
        model.eval()

        test_mape, test_rmse, test_mae = list(), list(), list()

        for i, (feat, label) in enumerate(test_dataloader.get_iterator()):
            feat = torch.FloatTensor(feat).to(device)
            label = torch.FloatTensor(label).to(device)

            if torch.sum(scaler.inverse_transform(label)) <= 0.001:
                continue

            pred = model(self.vec_city01, self.vec_city02, self.vec_city03, self.vec_city04, feat, True)
            pred = pred.transpose(1, 2).reshape((-1, feat.size(2)))
            label = label.reshape((-1, label.size(2)))

            mae_test, rmse_test, mape_test = masked_loss(scaler.inverse_transform(pred), scaler.inverse_transform(label))

            test_mae.append(mae_test.item())
            test_rmse.append(rmse_test.item())
            test_mape.append(mape_test.item())

        test_rmse = np.mean(test_rmse)
        test_mae = np.mean(test_mae)
        test_mape = np.mean(test_mape)

        return test_mae, test_rmse, test_mape

    def evaluate(self, model, scaler, test_dataloader):
        # 加载参数
        device = self.device
        model.eval()
        list_true, list_pred = [], []
        result = {'MAE': np.zeros(self.args.pre_len), 'RMSE': np.zeros(self.args.pre_len), 'MAPE': np.zeros(self.args.pre_len)}
        for feat, label in test_dataloader.get_iterator():
            feat = torch.FloatTensor(feat).to(device)
            label = torch.FloatTensor(label).to(device)
            label = label.permute(0, 2, 1)
            if torch.sum(scaler.inverse_transform(label)) <= 0.001:
                continue

            pred = model(self.vec_city01, self.vec_city02, self.vec_city03, self.vec_city04, feat, True)
            list_pred.append(scaler.inverse_transform(pred.cpu().detach()))
            list_true.append(scaler.inverse_transform(label.cpu().detach()))
        list_pred = torch.cat(list_pred, dim=0)
        list_true = torch.cat(list_true, dim=0)
        for i in range(self.args.pre_len):
            true_i = list_true[:, :, i]
            pred_i = list_pred[:, :, i]
            MAPE = torch.abs((pred_i - true_i) / true_i).mean()
            RMSE = mean_squared_error(pred_i, true_i) ** 0.5
            MAE = mean_absolute_error(pred_i, true_i)
            result['MAE'][i] += MAE
            result['RMSE'][i] += RMSE
            result['MAPE'][i] += MAPE
        result['MAE'] = np.round(result['MAE'], 5)
        result['RMSE'] = np.round(result['RMSE'], 5)
        result['MAPE'] = np.round(result['MAPE'], 5)
        return result

    def model_train(self, args, model, optimizer, scaler, train_dataloader, test_dataloader, val_dataloader):
        # 加载参数
        device = self.device

        # 原始代码
        dur = []
        epoch = 1
        best = 999999999999999
        acc = list()

        step_per_epoch = train_dataloader.get_num_batch()
        total_step = 200 * step_per_epoch

        while epoch <= args.epoch:
            start_step = epoch * step_per_epoch
            if self.type == 'fine-tune' and epoch > 1000:
                args.val = True
            mae_train, rmse_train, mae_val, rmse_val, mae_test, rmse_test, mape_test, train_acc = self.train(dur, model, optimizer, scaler, total_step, start_step, train_dataloader, test_dataloader, val_dataloader)
            print(f'Epoch {epoch} | acc_train: {train_acc: .4f} | mae_train: {mae_train: .4f} | rmse_train: {rmse_train: .4f} | mae_val: {mae_val: .4f} | rmse_val: {rmse_val: .4f} | mae_test: {mae_test: .4f} | rmse_test: {rmse_test: .4f} | mape_test: {mape_test: .4f} | Time(s) {dur[-1]: .4f}')
            epoch += 1
            acc.append(train_acc)
            if mae_val <= best:
                if self.type == 'fine-tune' and mae_val > 0.001:
                    best = mae_val
                    state = dict([('model', copy.deepcopy(model.state_dict())),
                                  ('optim', copy.deepcopy(optimizer.state_dict())),
                                  ('domain_classifier', copy.deepcopy(self.domain_classifier.state_dict()))])
                    cnt = 0
                elif self.type == 'pretrain':
                    best = mae_val
                    state = dict([('model', copy.deepcopy(model.state_dict())),
                                  ('optim', copy.deepcopy(optimizer.state_dict())),
                                  ('domain_classifier', copy.deepcopy(self.domain_classifier.state_dict()))])
                    cnt = 0
            else:
                cnt += 1
            if cnt == args.patience or epoch > args.epoch:  # 早停机制
                print(f'Stop!!')  # 触发早停
                print(f'Avg acc: {np.mean(acc)}')  # 打印准确率
                break
        print("Optimization Finished!")
        return state

    def train_step(self):
        # 加载参数
        args = self.args
        device = self.device

        self.state = g = None, None
        batch_seen = 0

        bak_epoch = args.epoch
        bak_val = args.val
        bak_test = args.test
        self.type = 'pretrain'
        pretrain_model_path = (f'./Data/DastNet/pretrained/transfer_models/{args.dataset}/'
                               f'flow_model4_DastNet_epoch_{args.epoch}.pkl')
        if os.path.exists(pretrain_model_path):                               # 如果存在预训练模型
            print(f'Loading pretrained model at {pretrain_model_path}')       # 那么加载预训练模型
            self.state = torch.load(pretrain_model_path, map_location='cpu')  # 设备装载预训练模型
        else:
            print(f'No existing pretrained model at {pretrain_model_path}')
            args.val = args.test = False
            datasets = ['metr-la', 'pems-bay', 'shenzhen', 'chengdu']
            dataset_bak = args.dataset      # 备份暂存数据集
            labelrate_bak = args.labelrate  # 备份暂存标签比例
            args.labelrate = 100
            dataset_count = 0

            for dataset in [item for item in datasets if item not in [dataset_bak]]:
                dataset_count = dataset_count + 1

                print(f'\n\n****************************************************************************************************************')
                print(f'dataset: {dataset}, model: {args.model}, pre_len: {args.pre_len}, labelrate: {args.labelrate}')
                print(f'****************************************************************************************************************\n\n')

                if dataset == 'chengdu':
                    g = self.vec_city01
                elif dataset == 'metr-la':
                    g = self.vec_city02
                elif dataset == 'pems-bay':
                    g = self.vec_city03
                elif dataset == 'shenzhen':
                    g = self.vec_city04

                args.dataset = dataset
                train_X = self.data[dataset]['train']['x'][..., 0]
                train_Y = self.data[dataset]['train']['y'][..., 0]
                test_X = self.data[dataset]['test']['x'][..., 0]
                test_Y = self.data[dataset]['test']['y'][..., 0]
                val_X = self.data[dataset]['val']['x'][..., 0]
                val_Y = self.data[dataset]['val']['y'][..., 0]
                train_dataloader = MyDataLoader(torch.FloatTensor(train_X), torch.FloatTensor(train_Y), batch_size=args.batch_size)
                test_dataloader = MyDataLoader(torch.FloatTensor(test_X), torch.FloatTensor(test_Y), batch_size=args.batch_size)
                val_dataloader = MyDataLoader(torch.FloatTensor(val_X), torch.FloatTensor(val_Y), batch_size=args.batch_size)
                adj = torch.tensor(self.data[dataset]['adj_init'])
                scaler = self.data[dataset]['scaler']
                model = DASTNet(input_dim=args.vec_dim, hidden_dim=args.hidden_dim, encode_dim=args.enc_dim,
                                device=device, batch_size=args.batch_size, etype=args.etype, pre_len=args.pre_len,
                                dataset=args.dataset, finetune_dataset=dataset_bak, adj_city01=self.adj_city01,
                                adj_city02=self.adj_city02, adj_city03=self.adj_city03, adj_city04=self.adj_city04).to(device)
                optimizer = optim.SGD([{'params': model.parameters()},
                                       {'params': self.domain_classifier.parameters()}], lr=args.learning_rate, momentum=0.8)  # 优化两组模型参数

                if dataset_count != 1:                              # 若非第一轮训练
                    model.load_state_dict(self.state['model'])      # 加载参数--模型
                    optimizer.load_state_dict(self.state['optim'])  # 加载参数--优化器

                self.state = self.model_train(args, model, optimizer, scaler, train_dataloader, test_dataloader, val_dataloader)

            print(f'Saving model to {pretrain_model_path} ...')
            torch.save(self.state, pretrain_model_path)
            args.dataset = dataset_bak      # 取出缓存：数据集
            args.labelrate = labelrate_bak  # 取出缓存：标签比例
            args.val = bak_val              # 取出缓存：验证与否
            args.test = bak_test            # 取出缓存：测试与否

    def test_step(self):
        # 加载参数
        args = self.args
        device = self.device

        # 原始代码
        self.type = 'fine-tune'
        args.epoch = 2000

        print(f'\n\n*******************************************************************************************')
        print(f'dataset: {args.dataset}, model: {args.model}, pre_len: {args.pre_len}, labelrate: {args.labelrate}, seed: {args.division_seed}')
        print(f'*******************************************************************************************\n\n')

        if args.dataset == 'chengdu':
            g = self.vec_city01
        elif args.dataset == 'metr-la':
            g = self.vec_city02
        elif args.dataset == 'pems-bay':
            g = self.vec_city03
        elif args.dataset == 'shenzhen':
            g = self.vec_city04

        train_X = self.data[args.dataset]['train']['x'][..., 0]
        train_Y = self.data[args.dataset]['train']['y'][..., 0]
        test_X = self.data[args.dataset]['test']['x'][..., 0]
        test_Y = self.data[args.dataset]['test']['y'][..., 0]
        val_X = self.data[args.dataset]['val']['x'][..., 0]
        val_Y = self.data[args.dataset]['val']['y'][..., 0]
        train_dataloader = MyDataLoader(torch.FloatTensor(train_X), torch.FloatTensor(train_Y),
                                        batch_size=args.batch_size)
        test_dataloader = MyDataLoader(torch.FloatTensor(test_X), torch.FloatTensor(test_Y), batch_size=args.batch_size)
        val_dataloader = MyDataLoader(torch.FloatTensor(val_X), torch.FloatTensor(val_Y), batch_size=args.batch_size)
        adj = torch.tensor(self.data[args.dataset]['adj_init'])
        scaler = self.data[args.dataset]['scaler']
        model = DASTNet(input_dim=args.vec_dim, hidden_dim=args.hidden_dim, encode_dim=args.enc_dim,
                        device=device, batch_size=args.batch_size, etype=args.etype, pre_len=args.pre_len,
                        dataset=args.dataset, finetune_dataset=args.dataset, adj_city01=self.adj_city01,
                        adj_city02=self.adj_city02, adj_city03=self.adj_city03, adj_city04=self.adj_city04).to(device)
        optimizer = optim.SGD([{'params': model.parameters()},
                               {'params': self.domain_classifier.parameters()}], lr=args.learning_rate, momentum=0.8)
        model.load_state_dict(self.state['model'])
        optimizer.load_state_dict(self.state['optim'])

        if args.labelrate != 0:
            test_state = self.model_train(args, model, optimizer, scaler, train_dataloader, test_dataloader, val_dataloader)
            model.load_state_dict(test_state['model'])
            optimizer.load_state_dict(test_state['optim'])

        res = self.evaluate(model, scaler, test_dataloader)
        print(res['MAE'])
        print(res['RMSE'])
        print(res['MAPE'])

        # 输出结果
        print('MAE:', np.mean(res['MAE']), 'RMSE:', np.mean(res['RMSE']))
        test_result = {"test/mae": np.mean(res['MAE']),
                       "test/rmse": np.mean(res['RMSE']),
                       "test/mape": np.mean(res['MAPE'])}
        for step in range(1, self.args.horizon + 1):
            test_result[f'timestep_{step}_mae_loss'] = res['MAE'][step - 1]
            test_result[f'timestep_{step}_rmse_loss'] = res['RMSE'][step - 1]
            test_result[f'timestep_{step}_mape_loss'] = res['MAPE'][step - 1]
        return test_result
