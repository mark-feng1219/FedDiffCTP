import torch
from collections import OrderedDict

def aggregate_local_train_result(local_train_results):
    # 聚合所有客户端上传的参数以及损失
    return {
        'state_dict': aggregate_local_train_state_dicts(
            [ltr['state_dict'] for ltr in local_train_results]
        ),
        'log': aggregate_local_logs(
            [ltr['log'] for ltr in local_train_results]
        )
    }

def aggregate_local_train_state_dicts(local_train_state_dicts):
    # 聚合所有客户端上传的参数
    agg_state_dict = OrderedDict()
    for name in local_train_state_dicts[0]:         # 对每类参数进行聚合
        agg_state_dict[name] = torch.zeros_like(local_train_state_dicts[0][name], dtype=torch.float)
        for state_dict in local_train_state_dicts:  # 使用FedAvg算法
            agg_state_dict[name] += state_dict[name]
        agg_state_dict[name] /= len(local_train_state_dicts)
    return agg_state_dict

def aggregate_local_logs(local_logs):
    # 聚合训练或测试的损失
    agg_log = {}
    for key in local_logs[0]:
        agg_log[key] = 0
        for log in local_logs:                                # 对每个本地日志
            if key == 'num_sample':
                agg_log[key] += log[key]                      # 累计样本数
            else:
                agg_log[key] += log[key] * log['num_sample']  # 累计损失
    for key in agg_log:
        if key != 'num_sample':                               # 关键字不为num_sample
            agg_log[key] /= agg_log['num_sample']             # num_sample为所有客户端样本数量总和
    return agg_log
