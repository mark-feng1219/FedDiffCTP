import math
import torch
import logging
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

'''
训练有条件的扩散模型
输入：训练好的时空嵌入
输出：训练好的扩散模型
'''
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

def generate_original_PE(length: int, d_model: int) -> torch.Tensor:
    """Generate positional encoding as described in original paper.  :class:`torch.Tensor`

    Parameters
    ----------
    length:
        Time window length, i.e. K.
    d_model:
        Dimension of the model vector.

    Returns
    -------
        Tensor of shape (K, d_model).
    """
    PE = torch.zeros((length, d_model))

    pos = torch.arange(length).unsqueeze(1)
    PE[:, 0::2] = torch.sin(pos / torch.pow(1000, torch.arange(0, d_model, 2, dtype=torch.float32)/d_model))
    PE[:, 1::2] = torch.cos(pos / torch.pow(1000, torch.arange(1, d_model, 2, dtype=torch.float32)/d_model))

    return PE

def get_beta_schedule(beta_schedule, *, beta_start, beta_end, num_diffusion_timesteps):
    # 作用：获取beta schedule
    if beta_schedule == "quad":
        betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_diffusion_timesteps, dtype=np.float64) ** 2
    elif beta_schedule == "linear":
        betas = np.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":
        betas = 1.0 / np.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64)
    else:
        raise NotImplementedError(beta_schedule)
    assert betas.shape == (num_diffusion_timesteps,)
    return betas

def noise_estimation_loss(model,
                          x0: torch.Tensor,
                          info_t: torch.Tensor,
                          t: torch.Tensor,
                          e: torch.Tensor,
                          b: torch.Tensor, keepdim=False):
    a = (1-b).cumprod(dim=0).index_select(0, t).view(-1, 1, 1)
    x = x0 * a.sqrt() + e * (1.0 - a).sqrt()
    output = model(x, t.float(), info_t)
    """
    Tensor:(128, 2, 64) -> sum(dim=(1, 2)) -> Tensor:(128)
    作用：对每个样本的所有特征误差进行求和
    """
    if keepdim:
        return (e - output).square().sum(dim=(1, 2))
    else:
        return (e - output).square().sum(dim=(1, 2)).mean(dim=0)

def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1)
    return a

def generalized_steps(x, condition, seq, model, b, **kwargs):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        x0_preds = []
        xs = [x]
        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            next_t = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, next_t.long())
            xt = xs[-1].to(x.device)
            et = model(xt, t, condition)
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()  # 值突然变大
            x0_preds.append(x0_t.to('cpu'))
            c1 = kwargs.get("eta", 0) * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next.to('cpu'))
    return xs, x0_preds

class Diffusion(object):
    def __init__(self, config):
        self.config = config
        self.device = torch.device(f'cuda:{config.device}')
        betas = get_beta_schedule(
            beta_schedule=config.beta_schedule,
            beta_start=config.beta_start,
            beta_end=config.beta_end,
            num_diffusion_timesteps=config.num_diffusion_timesteps,
        )
        betas = self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = betas.shape[0]

        alphas = 1.0 - betas
        alphas_cumprod = alphas.cumprod(dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1).to(self.device), alphas_cumprod[:-1]], dim=0)
        posterior_variance = (betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))  # 后验方差
        self.model = NoisePredictor_1(config.hidden_dim, config.trans_model_dim, config.hidden_dim,
                                      config.trans_timeEmb_dim, config.trans_layer_num, config.trans_dropout)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr, eps=0.00000001)

    def train(self, train_loader, state_dict=None):
        if state_dict is not None:                  # 存在预训练模型参数
            self.model.load_state_dict(state_dict)  # 加载预训练模型参数
        self.model = self.model.to(self.device)     # 移动模型至计算设备
        start_epoch, step = 0, 0                    # 从头训练
        for epoch in range(start_epoch, self.config.diffusion_epoch_num):
            total_loss = 0.0
            num_sample = 0
            for i, (info_t, x) in enumerate(train_loader):
                batch_size = x.size(0)  # x -> torch.Size([128, 2, 64])
                self.model.train()      # 训练模式
                step += 1               # 步数加一

                info_t = info_t.to(self.device)  # 移至设备
                x = x.to(self.device)            # 移至设备
                e = torch.randn_like(x)          # e -> torch.Size([128, 2, 64]) & 论文中的epsilon噪声
                b = self.betas                   # b -> torch.Size([1000])

                t = torch.randint(low=0, high=self.num_timesteps, size=(batch_size,)).to(self.device)
                loss = noise_estimation_loss(self.model, x, info_t, t, e, b)
                total_loss += loss.item() * batch_size
                num_sample += batch_size

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            logging.info(f"epoch: {epoch}, loss: {total_loss / num_sample}")

    def sample(self, condition, sample_num, state_dict=None):
        """
        emb_samples = 12000 * 2 * 64
        """
        if state_dict is not None:                  # 存在预训练模型参数
            self.model.load_state_dict(state_dict)  # 加载预训练模型参数
        self.model = self.model.to(self.device)     # 移动模型至计算设备
        self.model.train()                          # 训练模式
        emb_samples = []
        x = torch.randn(sample_num, 2, self.config.hidden_dim).to(self.device)  # 定义随机噪声
        condition = condition[:sample_num]
        condition = condition.to(self.device)
        skip = self.num_timesteps // 20
        seq = range(0, self.num_timesteps, skip)
        xs = generalized_steps(x, condition, seq, self.model, self.betas, eta=0)
        res = xs[0][-1]
        emb_samples.append(res)
        emb_samples = torch.cat(emb_samples, dim=0).to(self.device)
        return emb_samples

class NoisePredictor_1(nn.Module):
    """ 基于Transformer的噪声预测器 """
    def __init__(self, d_input, d_model, d_output, d_timeEmb, layer_num, dropout):
        super().__init__()
        self.d_input = d_input
        self.d_model = d_model
        self.d_output = d_output
        self.d_timeEmb = d_timeEmb
        self.layer_num = layer_num
        self.encoder = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d_model, nhead=8,
                                      dropout=dropout, batch_first=True) for _ in range(layer_num)])

        self.embedding = nn.Linear(d_input, d_model)
        self.out_net = nn.Linear(d_model, d_output)
        self.generate_PE = generate_original_PE  # 生成位置嵌入函数
        sin_pos_emb = SinusoidalPosEmb(d_model)  # 正弦位置嵌入函数
        self.step_mlp = nn.Sequential(
            sin_pos_emb,
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.timeEmb_mlp = nn.Linear(self.d_timeEmb, d_model)

    def forward(self, x, t, timeEmb):
        """
        Mode:
            Pre-conditioning strategy
        Args:
            x = batch_size * gru_layer_num * hidden_num
            timeEmb = batch_size * step_num
            t = batch_size
        Return:
            output = batch_size * gru_layer_num * output_dim
        """
        gru_layer_num = x.shape[1]                                        # GRU的层数
        timeEmb = self.timeEmb_mlp(timeEmb)                               # torch.Size([128, 64])
        timeEmb = timeEmb.unsqueeze(1)                                    # torch.Size([128, 1, 64])
        timeEmb = torch.repeat_interleave(timeEmb, gru_layer_num, dim=1)  # torch.Size([128, 2, 64])

        step = self.step_mlp(t)
        step = step.unsqueeze(1)
        step_emb = torch.repeat_interleave(step, gru_layer_num, dim=1)

        # 嵌入模块
        encoding = self.embedding(x)
        encoding.add_(step_emb)
        condition = timeEmb

        # 添加位置编码
        positional_encoding = self.generate_PE(gru_layer_num, self.d_model)
        positional_encoding = positional_encoding.to(encoding.device)
        encoding.add_(positional_encoding)

        # 输入至编码器中
        for layer in self.encoder:
            encoding.add_(condition)
            encoding = layer(encoding)

        output = self.out_net(encoding)
        return output

class NoisePredictor_2(nn.Module):
    """ 基于Transformer的噪声预测器 """
    def __init__(self, d_input, d_model, d_output, d_timeEmb, layer_num, dropout):
        super().__init__()
        self.d_input = d_input
        self.d_model = d_model
        self.d_output = d_output
        self.d_timeEmb = d_timeEmb
        self.layer_num = layer_num
        self.encoder = nn.ModuleList([nn.TransformerEncoderLayer(d_model=d_model, nhead=8,
                                      dropout=dropout, batch_first=True) for _ in range(layer_num)])
        self.embedding = nn.Linear(d_input, d_model)
        self.out_net = nn.Linear(d_model, d_output)
        self.generate_PE = generate_original_PE
        sin_pos_emb = SinusoidalPosEmb(d_model)
        self.step_mlp = nn.Sequential(
            sin_pos_emb,
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        self.timeEmb_mlp = nn.Linear(self.d_timeEmb, d_model)
        self.forQueryFunc = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
        )

    def forward(self, x, t, timeEmb) -> torch.Tensor:
        """
        Mode:
            Pre-adaptive conditioning strategy
        Args:
            x = batch_size * gru_layer_num * hidden_num
            timeEmb = batch_size * step_num
            t = batch_size
        Return:
            output = batch_size * gru_layer_num * output_dim
        """
        xEmb = self.embedding(x)             # torch.Size([128, 2, 64])
        gru_layer_num = x.shape[1]           # GRU的层数

        timeEmb = self.timeEmb_mlp(timeEmb)  # torch.Size([128, 64])
        timeEmb = timeEmb.unsqueeze(2)       # torch.Size([128, 64, 1])

        xQuery = self.forQueryFunc(xEmb)     # torch.Size([128, 2, 64])
        score = torch.bmm(xQuery, timeEmb)   # torch.Size([128, 2, 1])
        score = F.softmax(score, dim=2)      # torch.Size([128, 2, 1])

        condition = torch.bmm(score, torch.transpose(timeEmb, 1, 2))

        step = self.step_mlp(t)
        step = step.unsqueeze(1)
        step_emb = torch.repeat_interleave(step, gru_layer_num, dim=1)

        encoding = xEmb
        encoding = encoding + step_emb

        # 添加位置编码
        positional_encoding = self.generate_PE(gru_layer_num, self.d_model)
        positional_encoding = positional_encoding.to(encoding.device)
        encoding.add_(positional_encoding)

        # 输入至编码器中
        for layer in self.encoder:
            encoding.add_(condition)
            encoding = layer(encoding)

        output = self.out_net(encoding)
        return output
