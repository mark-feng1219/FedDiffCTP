import torch
import torch.nn as nn
from torch.autograd import Function
from torch_geometric.data import Data
from typing import Optional, Any, Tuple

from Model.GraphNet import GraphNet

"""
仅供学习梯度反转层，不参与算法对比
网络由三部分构成：特征提取器、回归器和判别器
"""
class CcFTL_Model(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, his_num, horizon):
        super().__init__()
        self.feature_extractor = FeatureExtractor(input_size, hidden_size, output_size, his_num, horizon)
        self.data_regressor = DataRegressor(input_size, hidden_size, output_size)
        self.domain_discriminator = DomainDiscriminator(2 * 64, 128, 4, True)
        self.reverse_layer = GradientReverseLayer()

    def forward(self, input_data):
        # 获取预测结果
        feature = self.feature_extractor(input_data)
        regression = self.data_regressor(input_data, feature)

        # 获取预测标签
        feature = torch.mean(feature, dim=0)
        feature = feature.flatten(1, 2)
        reverse_feature = self.reverse_layer(feature)
        domain_output = self.domain_discriminator(reverse_feature)

        return regression, domain_output

class DomainDiscriminator(nn.Module):
    """ 使用两层的多层感知机作为判别器 """
    def __init__(self, input_size, hidden_size, output_size, batch_norm=True):
        """
        input_size: 输入特征的维度
        output_size: 领域数量
        """
        super().__init__()
        if batch_norm:
            self.layers = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, output_size),
            )
        else:
            self.layers = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
                nn.Linear(hidden_size, output_size),
            )

    def forward(self, x):
        output = self.layers(x)
        return output

class GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx: Any, input: torch.Tensor, coeff: Optional[float] = 1.) -> torch.Tensor:
        ctx.coeff = coeff
        output = input * 1.0
        return output

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, Any]:
        return grad_output.neg() * ctx.coeff, None

class GradientReverseLayer(nn.Module):
    def __init__(self):
        super(GradientReverseLayer, self).__init__()

    def forward(self, *input):
        return GradientReverseFunction.apply(*input)

"""
GRU+Graph Network网络
"""
class FeatureExtractor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, his_num, horizon):
        super().__init__()
        self.his_num = his_num
        self.horizon = horizon
        self.GraphNetwork = GraphNet(node_input_size=hidden_size, edge_input_size=1, global_input_size=hidden_size,
                                     hidden_size=256, updated_node_size=128, updated_edge_size=128, updated_global_size=128,
                                     node_output_size=hidden_size, gn_layer_num=2, activation='ReLU', dropout=0)
        self.encoder = nn.GRU(input_size, hidden_size, num_layers=2)

    def forward(self, data):
        """
        Funs:
            return spatio-temporal embedding
        Args:
            data = {'x': X, 'edge_attr': edge_attr, 'edge_index': edge_index}
            X = batch_size * step_num * node_num * in_dim
            edge_attr = torch.Size([edge_num])
            edge_index = torch.Size([2, edge_num])
        Return:
            emb_st = node_num * batch_size * layer_num * hidden_size
        """
        X = data['x']
        edge_attr = data['edge_attr']
        edge_index = data['edge_index']
        batch_size, node_num = X.shape[0], X.shape[2]
        X = X.permute(1, 0, 2, 3).flatten(1, 2)  # X = step_num * (batch_size * node_num) * in_dim
        _, emb_t = self.encoder(X)
        layer_num, hidden_size = emb_t.shape[0], emb_t.shape[-1]
        emb_t = emb_t.view(layer_num, batch_size, node_num, hidden_size).permute(2, 1, 0, 3)
        emb_st = self.GraphNetwork(
            Data(x=emb_t,
                 edge_index=edge_index.to(X.device),
                 edge_attr=edge_attr.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(X.device))
        )
        return emb_st

class DataRegressor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.decoder = nn.GRU(input_size, hidden_size, num_layers=2)
        self.out_net = nn.Linear(hidden_size, output_size)

    def forward(self, data, feature):
        """
        Funs:
            return spatio-temporal predicted results
        Args:
            X = batch_size * step_num * node_num * in_dim
            Y = batch_size * step_num * node_num * in_dim
            feature = node_num * batch_size * layer_num * hidden_size
        Return:
            out = batch_size * step_num * node_num * in_dim
        """
        X = data['x']
        Y = data['y']
        step_num = X.shape[1]
        node_num = X.shape[2]
        batch_size = X.shape[0]
        X = X.permute(1, 0, 2, 3).flatten(1, 2)
        Y = Y.permute(1, 0, 2, 3).flatten(1, 2)
        emb_st = feature.permute(2, 1, 0, 3).flatten(1, 2)  # layer_num * (batch_size * node_num) * hidden_size
        if self.training:
            input_data = torch.cat((X[-1:], Y[:-1]), dim=0)
            output, _ = self.decoder(input_data, emb_st)
            out = self.out_net(output)
            out = out.view(step_num, batch_size, node_num, out.shape[-1]).permute(1, 0, 2, 3)
            return out
        else:
            output_steps = []
            last_input = X[-1:]
            last_hidden = emb_st
            for step in range(step_num):
                last_input = last_input.contiguous()
                last_hidden = last_hidden.contiguous()
                output, last_hidden = self.decoder(last_input, last_hidden)
                out = self.out_net(output)
                output_steps.append(out)
                last_input = out  # 使用预测值
            res = torch.cat(output_steps, dim=0)
            res = res.view(step_num, batch_size, node_num, res.shape[-1]).permute(1, 0, 2, 3)
            return res
