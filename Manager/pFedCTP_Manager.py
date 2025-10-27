import torch
import numpy as np
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from torch_geometric.data import Data, Dataset
from torch_geometric.loader import DataLoader

from DataPreprocess.DataLoader import load_data

from Model.pFedCTP.ST_Net import STNET

"""
https://github.com/ZYuSdu/pFedCTP/blob/main/utils/metrics.py
"""
def metric_func(Pred, Y, scaler):
    """
    Pred = sample_num * node_num * step_num
    Y = sample_num * node_num * step_num
    """
    pred = scaler.inverse_transform(Pred.detach().cpu())
    y = scaler.inverse_transform(Y.detach().cpu())
    result = {}
    times=pred.shape[-1]
    result['RMSE'], result['MAE'] = np.zeros(times), np.zeros(times)
    result['MAPE'] = np.zeros(times)
    for i in range(times):
        y_i = y[:, :, i]
        pred_i = pred[:, :, i]
        RMSE = mean_squared_error(pred_i, y_i) ** 0.5
        MAPE = torch.abs((pred_i - y_i) / y_i).mean()
        MAE = mean_absolute_error(pred_i, y_i)
        result['MAE'][i] += MAE
        result['RMSE'][i] += RMSE
        result['MAPE'][i] += MAPE
    result['MAE']=np.round(result['MAE'], 5)
    result['RMSE'] = np.round(result['RMSE'], 5)
    result['MAPE'] = np.round(result['MAPE'], 5)
    print("predict the next "+str(times)+" steps:")
    return result

"""
https://github.com/ZYuSdu/pFedCTP/blob/main/utils/data_utils.py
"""
class traffic_dataset(Dataset):
    def __init__(self, data, mode):
        super().__init__()
        self.scaler = data['scaler']
        self.A_list = data['A_list']
        self.str_init = data['str_init']
        self.edge_index_list = data['edge_index']
        self.x_list = data[mode]['x'].transpose(1, 2)
        self.y_list = data[mode]['y'].transpose(1, 2)[..., 0]

    def __len__(self):
        data_length = self.x_list.shape[0]
        return data_length

    def __getitem__(self, index):
        x_data = self.x_list[index: index + 1]
        y_data = self.y_list[index: index + 1]
        node_num = self.A_list.shape[0]
        data_i = Data(node_num=node_num, x=x_data, y=y_data)
        return data_i

"""
https://github.com/ZYuSdu/pFedCTP/blob/main/clients/base_client.py
"""
class BaseClient(object):
    def __init__(self, id, name, dataset, options, model: nn.Module):
        self.id = id
        self.options = options
        self.name = name
        if self.name == options['target_city']:
            self.notTarget = False
        else:
            self.notTarget = True
        self.inner_lr = options['lr']
        self.num_batch_size = options['batch_size']
        self.device = torch.device(f"cuda:{options['device']}")
        self.model = model
        self.dataset = dataset
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.inner_lr)
        self.criterion = nn.MSELoss().to(self.device)
        self.mu = 0.1

    def train_client_sampleData(self):
        all_loss = 0
        for epoch in range(self.options['source_epochs']):
            self.model.train()
            data, _ = self.getSampledData()
            self.optimizer.zero_grad()
            st_output = self.model(data)
            loss = self.calculate_loss(st_output, data.y)
            all_loss += loss.item()
            loss.backward()
            self.optimizer.step()
        return self.name + ':' + str(all_loss / self.options['source_epochs'])

    def getSampledData(self):
        batch_size = self.options['batch_size']
        permutation = torch.randperm(self.dataset.x_list.shape[0])
        indices = permutation[0: batch_size]
        x_data = self.dataset.x_list[indices]
        y_data = self.dataset.y_list[indices]
        node_num = self.dataset.A_list.shape[0]
        data = Data(node_num=node_num, x=x_data, y=y_data)
        data.edge_index = self.dataset.edge_index_list
        data.str_init = self.dataset.str_init
        A_wave = self.dataset.A_list.float()
        return data.cuda(), A_wave.cuda()

    def adaptive_set_parameters_list(self, params_list):
        with torch.no_grad():
            avg = []
            for p, d in zip(self.model.parameters(), params_list):
                a = F.cosine_similarity(p.data, d.data, dim=0)
                sim = torch.mean(a)
                avg.append(sim)
                p.data.copy_(p.data + sim * (d.data - p.data))

    def calculate_loss(self, out, y):
        loss_predict = self.criterion(out, y)
        return loss_predict

    def set_parameters_list(self, params_list: list):
        with torch.no_grad():
            for p, d in zip(self.model.parameters(), params_list):
                p.data.copy_(d.data)

    def set_shared_parameters_list(self, params_list: list):
        with torch.no_grad():
            ps_pred = [p.data.clone().detach() for p in self.model.stPredictor.parameters()]
            ps_spatial = [p.data.clone().detach() for p in self.model.spatialModel.parameters()]
            ps_gene = [p.data.clone().detach() for p in self.model.stPare.parameters()]

        self.set_parameters_list(params_list)

        with torch.no_grad():
            for p, d in zip(self.model.spatialModel.parameters(), ps_spatial):
                # 设置参数的值
                p.data.copy_(d.data)
            for p, d in zip(self.model.stPredictor.parameters(), ps_pred):
                # 设置参数的值
                p.data.copy_(d.data)
            for p, d in zip(self.model.stPare.parameters(), ps_gene):
                # 设置参数的值
                p.data.copy_(d.data)

    def set_ada_shared_parameters_list(self, params_list: list):
        with torch.no_grad():
            ps_pred = [p.data.clone().detach() for p in self.model.stPredictor.parameters()]
            ps_spatial = [p.data.clone().detach() for p in self.model.spatialModel.parameters()]
            ps_gene = [p.data.clone().detach() for p in self.model.stPare.parameters()]

        self.adaptive_set_parameters_list(params_list)

        with torch.no_grad():
            for p, d in zip(self.model.spatialModel.parameters(), ps_spatial):
                p.data.copy_(d.data)                    # 设置参数的值
            for p, d in zip(self.model.stPredictor.parameters(), ps_pred):
                p.data.copy_(d.data)                    # 设置参数的值
            for p, d in zip(self.model.stPare.parameters(), ps_gene):
                p.data.copy_(d.data)                    # 设置参数的值

    def get_parameters_list(self) -> list:
        with torch.no_grad():
            ps = [p.data.clone().detach() for p in self.model.parameters()]
        return ps

class TargetClient(BaseClient):
    def __init__(self, id, name, train_dataset, test_dataset, options, model):
        super(TargetClient, self).__init__(id, name, train_dataset, options, model)
        self.train_dataset = train_dataset
        self.train_dataloader = DataLoader(self.train_dataset, batch_size=self.options['batch_size'],
                                           shuffle=True, num_workers=0, pin_memory=True)
        self.test_dataset = test_dataset
        self.test_dataloader = DataLoader(self.test_dataset, batch_size=self.options['batch_size'],
                                          shuffle=True, num_workers=0, pin_memory=True)
        self.scaler = train_dataset.scaler

    def source_dataloader(self):
        all_loss = 0
        count = 0
        self.model.train()
        for epoch in range(self.options['source_epochs']):
            for step, (data) in enumerate(self.train_dataloader):
                data.str_init = self.train_dataset.str_init
                data.edge_index = self.train_dataset.edge_index_list
                data = data.to(self.device)
                self.optimizer.zero_grad()
                out = self.model(data)
                loss = self.calculate_loss(out, data.y)
                all_loss += loss.item()
                count += 1
                loss.backward()
                self.optimizer.step()
        return self.name + ':' + str(all_loss / count)

    def target_test(self):
        with torch.no_grad():
            self.model.eval()
            for step, (data) in enumerate(self.test_dataloader):
                data.str_init = self.test_dataset.str_init
                data.edge_index = self.test_dataset.edge_index_list
                data = data.to(self.device)
                out = self.model(data)
                if step == 0:
                    outputs = out
                    y_label = data.y
                else:
                    outputs = torch.cat((outputs, out))
                    y_label = torch.cat((y_label, data.y))
            q_metric = metric_func(outputs, y_label, self.scaler)
        return q_metric

    def target_dataloader(self):
        for epoch in range(self.options['target_epochs']):
            self.model.train()
            for step, (data) in enumerate(self.train_dataloader):
                data.str_init = self.train_dataset.str_init
                data.edge_index = self.train_dataset.edge_index_list
                data = data.to(self.device)
                self.optimizer.zero_grad()
                out = self.model(data)
                loss = self.calculate_loss(out, data.y)
                loss.backward()
                self.optimizer.step()
        q_metric = self.target_test()
        return q_metric

"""
https://github.com/ZYuSdu/pFedCTP/blob/main/trainers/pFedCTP-Trans.py
"""
class Server:
    def __init__(self, args):
        self.args = args
        self.options = args.__dict__
        self.num_rounds = self.options['communicate_round']
        self.device = torch.device(f"cuda:{self.options['device']}")
        self.serverModel = STNET(self.options, 'server').to(self.device)
        self.latest_model = [p.data.clone().detach() for p in self.serverModel.parameters()]
        self.optimizer = optim.Adam(self.serverModel.parameters(), lr=self.options['lr'])
        self.criterion = nn.MSELoss().to(self.device)

    def setup_clients(self):
        all_clients = []
        for city in self.options['data_list']:
            model = STNET(self.options, city).to(self.device)
            if city == self.options['target_city']:
                data = load_data(self.args, city, True)
            else:
                data = load_data(self.args, city, False)
            train_dataset = traffic_dataset(data, 'train')
            test_dataset = traffic_dataset(data, 'test')
            client = TargetClient(0, city, train_dataset, test_dataset, self.options, model)
            all_clients.append(client)
        return all_clients

class pFedCTP_Manager:
    def __init__(self, args):
        # 定义设备
        self.args = args
        self.options = vars(args)
        self.device = torch.device('cuda:{}'.format(args.device))

        # 定义服务器和客户端
        self.server = Server(args)
        self.num_rounds = self.options['communicate_round']
        self.clients = self.server.setup_clients()
        self.num_clients = len(self.clients)
        self.train_clients = None
        self.test_client = None

    def select_clients(self):
        ind = np.random.permutation(self.num_clients)
        ind = ind[0:len(ind)]
        finial_ind = []
        for i in ind:
            if self.clients[i].name != self.options['target_city']:
                finial_ind.append(i)
            else:
                self.test_client = self.clients[i]
        arryed_cls = np.asarray(self.clients)
        self.train_clients = arryed_cls[finial_ind].tolist()

    def trainClients_Trans(self):
        client_loss = []
        for c in self.train_clients:
            if self.options['SharePart']:
                c.set_ada_shared_parameters_list(self.server.latest_model)
            else:
                c.adaptive_set_parameters_list(self.server.latest_model)
            client_loss.append(c.source_dataloader())  # 训练模型，记录损失
        print(client_loss)                             # 以列表形式打印损失

    def fine_tune_target(self):
        city = self.options['target_city']
        model = STNET(self.options, city).to(self.device)
        data = load_data(self.args, city, True)
        train_dataset = traffic_dataset(data, 'train')
        test_dataset = traffic_dataset(data, 'test')
        c = TargetClient(0, city, train_dataset, test_dataset, self.options, model)
        c.set_shared_parameters_list(self.server.latest_model)
        res = c.target_dataloader()
        return res

    def aggregate(self):
        params = {}
        count = 0
        for v in self.server.latest_model:
            params[count] = torch.zeros_like(v.data)
            count += 1

        index = len(self.train_clients)
        for j in range(len(self.train_clients)):
            clientModel = self.train_clients[j]
            count = 0
            for v in (clientModel.get_parameters_list()):
                params[count] += v.data / index
                count += 1
        count = 0
        for v in self.server.latest_model:
            v.data = params[count].data.clone()
            count += 1

    def train_step(self):
        for _ in range(self.num_rounds):
            self.select_clients()
            self.trainClients_Trans()
            self.aggregate()

    def test_step(self):
        res = self.fine_tune_target()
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
