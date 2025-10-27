import os
import time
import torch
import random
import importlib
import numpy as np
import logging, warnings
from argparse import ArgumentParser
from Function.process_result import aggregate_experiment_results

DATASETS = ['metr-la', 'pems-bay', 'shenzhen', 'chengdu']

if __name__ == '__main__':
    # Parameter Setting
    parser = ArgumentParser(description='Federated Learning')  # 创建ArgumentParser对象
    parser.add_argument('--manager', type=str, required=True)  # 在命令行中提供--manager参数
    parser.add_argument('--device', type=str, default=0)       # 在命令行中提供--device参数
    parser.add_argument('--model', type=str)                   # 在命令行中提供--model参数

    # Common Setting
    parser.add_argument('--target_day', type=int, default=3)
    parser.add_argument('--experiment_cnt', type=int, default=1)
    parser.add_argument('--data_list', type=str, default=DATASETS)
    parser.add_argument('--client_train_epoch', type=int, default=5)
    parser.add_argument('--first_train_epoch', type=int, default=10)
    parser.add_argument('--server_train_epoch', type=int, default=20)
    parser.add_argument('--communicate_round', type=int, default=100)
    parser.add_argument('--target_city', type=str, default='shenzhen')

    # Model and Train
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--his_num', type=int, default=12)
    parser.add_argument('--horizon', type=int, default=12)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--early_stop_patience', type=int, default=5)

    # MyMethod
    parser.add_argument('--trade_off', type=float, default=0.01)
    parser.add_argument('--use_pretrained_diffusion', action='store_true')
    parser.add_argument('--beta_schedule', type=str, default="linear")
    parser.add_argument('--beta_start', type=float, default=0.0001)
    parser.add_argument('--beta_end', type=float, default=0.02)
    parser.add_argument('--diffusion_epoch_num', type=int, default=30)
    parser.add_argument('--num_diffusion_timesteps', type=int, default=400)
    parser.add_argument('--trans_layer_num', type=int, default=4)
    parser.add_argument('--trans_model_dim', type=int, default=64)
    parser.add_argument('--trans_dropout', type=float, default=0.1)
    parser.add_argument('--trans_timeEmb_dim', type=int, default=12)

    # pFedCTP
    parser.add_argument('--message_dim', type=int, default=2, help='message dim')
    parser.add_argument('--hidden_dim', type=int, default=16, help='hidden dim')
    parser.add_argument('--gcn_layers', type=int, default=1, help='the layers of gcn')
    parser.add_argument('--SharePart', type=bool, default=True)
    parser.add_argument('--target_epochs', type=int, default=2, help='number of target client epochs')
    parser.add_argument('--source_epochs', type=int, default=4, help='number of source client epochs')
    args = parser.parse_args()

    # 日志记录
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(levelname)s - %(filename)s - %(asctime)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    # 忽略警告
    warnings.filterwarnings("always")
    warnings.filterwarnings("ignore", category=UserWarning)

    # 执行主函数
    start = time.time()
    res_list = []
    for _ in range(args.experiment_cnt):
        # 设置随机数种子
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        os.environ['PYTHONHASHSEED'] = str(args.seed)
        # 模型训练和测试
        module_name = f'Manager.{args.manager}'
        module = importlib.import_module(module_name)
        manager = getattr(module, args.manager)(args)   # 选定管理器
        manager.train_step()                            # 模型训练
        res = manager.test_step()                       # 模型测试
        res_list.append(res)                            # 记录结果
    final_res = aggregate_experiment_results(res_list)  # 统计结果
    end = time.time()

    # 计算执行时间
    start_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start))
    end_time = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end))
    execute_time = end - start
    hours = int(execute_time // 3600)
    minutes = int((execute_time % 3600) // 60)
    seconds = int(execute_time % 60)

    # 打印每个时间步
    print("打印每个时间步：")
    print('Test_MAE', final_res['test/mae'], 'Test_RMSE:', final_res['test/rmse'], 'Test_MAPE:', final_res['test/mape'])
    for timestep in range(1, args.horizon + 1):
        print(f"timestep_{timestep:02d}: "
              f"MAE: {final_res[f'timestep_{timestep}_mae_loss']:.2f}\t"
              f"RMSE: {final_res[f'timestep_{timestep}_rmse_loss']:.2f}\t"
              f"MAPE: {final_res[f'timestep_{timestep}_mape_loss']:.2%}", end='\n')

    # 输出实验结果
    print("最后的实验结果：")
    print(f"timestep_03: "
          f"MAE: {final_res['timestep_3_mae_loss']:.2f}\t"
          f"RMSE: {final_res['timestep_3_rmse_loss']:.2f}\t"
          f"MAPE: {final_res['timestep_3_mape_loss']:.2%}", end='\n')
    print(f"timestep_06: "
          f"MAE: {final_res['timestep_6_mae_loss']:.2f}\t"
          f"RMSE: {final_res['timestep_6_rmse_loss']:.2f}\t"
          f"MAPE: {final_res['timestep_6_mape_loss']:.2%}", end='\n')
    print(f"timestep_12: "
          f"MAE: {final_res['timestep_12_mae_loss']:.2f}\t"
          f"RMSE: {final_res['timestep_12_rmse_loss']:.2f}\t"
          f"MAPE: {final_res['timestep_12_mape_loss']:.2%}", end='\n')
    print(f"Average Res: "
          f"MAE: {final_res['test/mae']:.2f}\t"
          f"RMSE: {final_res['test/rmse']:.2f}\t"
          f"MAPE: {final_res['test/mape']:.2%}", end='\n')

    # 打印信息
    if args.model is None:
        print("选定的训练模型：", args.manager[:-8])
    else:
        print("选定的训练模型：", args.manager[:-8], args.model)
    print("选定的目标城市：", args.target_city)
    print("程序开始运行的时间：", start_time)
    print("程序结束运行的时间：", end_time)
    print(f"完整的程序运行时间：", f"{hours}小时{minutes}分钟{seconds}秒")
