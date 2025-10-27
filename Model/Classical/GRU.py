import torch
import torch.nn as nn

class GRUSeq2Seq(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(GRUSeq2Seq, self).__init__()
        self.encoder = nn.GRU(input_size, hidden_size, num_layers=2)  # 使用两层GRU作为编码器
        self.decoder = nn.GRU(input_size, hidden_size, num_layers=1)  # 使用两层GRU作为解码器
        self.fc = nn.Linear(hidden_size, output_size)                 # 使用一层FC映射输出

    def forward(self, data):
        """
        x: (batch_size, timestep, node_num, in_dim)
        y: (batch_size, timestep, node_num, out_dim)
        """
        x = data['x']
        y = data['y']
        x = x[..., 0:1]
        TeacherForcing = False
        init_hidden = torch.zeros(self.encoder.num_layers, x.size(0) * x.size(2), self.encoder.hidden_size).to(x.device)
        batch_size, step_num, node_num = y.shape[0], y.shape[1], y.shape[2]
        X = x.permute(1, 0, 2, 3).flatten(1, 2)       # timestep * (batch_size * node_num) * in_dim
        Y = y.permute(1, 0, 2, 3).flatten(1, 2)       # timestep * (batch_size * node_num) * out_dim
        _, enc_hidden = self.encoder(X, init_hidden)  # layer_num * (batch_size * node_num) * hidden_size
        enc_hidden = enc_hidden[-1:]
        if TeacherForcing:
            input_data = torch.cat((X[-1:], Y[:-1]), dim=0)       # 强制教学
            output, state = self.decoder(input_data, enc_hidden)  # timestep * (batch_size * node_num) * hidden_size
            out = self.fc(output)                                 # timestep * (batch_size * node_num) * output_size
            out = out.view(step_num, batch_size, node_num, out.shape[-1]).permute(1, 0, 2, 3)  # batch_size * timestep * node_num * out_dim
            return out
        else:
            output_steps = []
            last_input = X[-1:]  # timestep * (batch_size * node_num) * in_dim
            last_hidden = enc_hidden
            for step in range(step_num):
                output, last_hidden = self.decoder(last_input, last_hidden)
                out = self.fc(output)
                output_steps.append(out)
                last_input = out
            res = torch.cat(output_steps, dim=0)
            res = res.view(step_num, batch_size, node_num, res.shape[-1]).permute(1, 0, 2, 3)  # batch_size * timestep * node_num * out_dim
            return res
