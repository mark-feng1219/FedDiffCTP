import torch
from torch import nn
from torch_geometric.data import Data
from Model.GraphNet import GraphNet


class GRUwithGraph(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, his_num, horizon):
        super().__init__()
        self.his_num = his_num
        self.horizon = horizon
        self.GraphNetwork = GraphNet(node_input_size=hidden_size, edge_input_size=1, global_input_size=hidden_size,
                                     hidden_size=256, updated_node_size=128, updated_edge_size=128, updated_global_size=128,
                                     node_output_size=hidden_size, gn_layer_num=2, activation='ReLU', dropout=0)
        self.encoder = nn.GRU(input_size, hidden_size, num_layers=2)
        self.decoder = nn.GRU(input_size, hidden_size, num_layers=2)
        self.out_net = nn.Linear(hidden_size, output_size)

    def forward_encode(self, X, edge_index, edge_attr):
        """
        作用：时序数据接连通过GRU和GN模型，生成时间嵌入和空间嵌入
        Args:
            X = batch_size * step_num * node_num * in_dim
        Return:
            emb_t = node_num * batch_size * layer_num * hidden_size
            emb_st= node_num * batch_size * layer_num * hidden_size
        """
        batch_size, node_num = X.shape[0], X.shape[2]
        X = X.permute(1, 0, 2, 3).flatten(1, 2)        # X = step_num * (batch_size * node_num) * in_dim
        _, emb_t = self.encoder(X)
        layer_num, hidden_size = emb_t.shape[0], emb_t.shape[-1]
        emb_t = emb_t.view(layer_num, batch_size, node_num, hidden_size).permute(2, 1, 0, 3)
        emb_st = self.GraphNetwork(
            Data(x=emb_t,
                 edge_index=edge_index.to(X.device),
                 edge_attr=edge_attr.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).to(X.device))
        )
        return emb_st

    def forward_decode(self, X, Y, emb_st):
        """
        Args:
            X = batch_size * step_num * node_num * in_dim
            emb_st = node_num * batch_size * layer_num * hidden_size
        """
        step_num = X.shape[1]
        node_num = X.shape[2]
        batch_size = X.shape[0]
        X = X.permute(1, 0, 2, 3).flatten(1, 2)
        Y = Y.permute(1, 0, 2, 3).flatten(1, 2)
        emb_st = emb_st.permute(2, 1, 0, 3).flatten(1, 2)  # layer_num * (batch_size * node_num) * hidden_size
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
                output, last_hidden = self.decoder(last_input, last_hidden)
                out = self.out_net(output)
                output_steps.append(out)
                last_input = out  # 使用预测值
            res = torch.cat(output_steps, dim=0)
            res = res.view(step_num, batch_size, node_num, res.shape[-1]).permute(1, 0, 2, 3)
            return res

    def forward(self, X, Y, edge_index, edge_attr):
        emb_st = self.forward_encode(X, edge_index, edge_attr)
        output = self.forward_decode(X, Y, emb_st)
        return output
