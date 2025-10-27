# Hidden Dimension

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 16 --device 0 > ./Log/chengdu/FedDiffCTP_16_0.01.txt 2>&1 &

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 32 --device 1 > ./Log/chengdu/FedDiffCTP_32_0.01.txt 2>&1 &

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 64 --device 2 > ./Log/chengdu/FedDiffCTP_64_0.01.txt 2>&1 &


# Lambda

nohup python main.py --target_city metr-la --manager FedDiffCTP_Manager --hidden_dim 32 --trade_off 0.005 --device 0 > ./Log/metr-la/FedDiffCTP_32_0.005.txt 2>&1 &

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 64 --trade_off 0.005 --device 1 > ./Log/chengdu/FedDiffCTP_64_0.005.txt 2>&1 &

nohup python main.py --target_city pems-bay --manager FedDiffCTP_Manager --hidden_dim 32 --trade_off 0.005 --device 2 > ./Log/pems-bay/FedDiffCTP_32_0.005.txt 2>&1 &

nohup python main.py --target_city shenzhen --manager FedDiffCTP_Manager --hidden_dim 64 --trade_off 0.005 --device 3 > ./Log/shenzhen/FedDiffCTP_64_0.005.txt 2>&1 &


# Target Day(s)

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 64 --target_day 1 --device 0 > ./Log/chengdu/FedDiffCTP_64_0.01_1.txt 2>&1 &

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 64 --target_day 3 --device 1 > ./Log/chengdu/FedDiffCTP_64_0.01_3.txt 2>&1 &

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 64 --target_day 5 --device 2 > ./Log/chengdu/FedDiffCTP_64_0.01_5.txt 2>&1 &

nohup python main.py --target_city chengdu --manager FedDiffCTP_Manager --hidden_dim 64 --target_day 7 --device 3 > ./Log/chengdu/FedDiffCTP_64_0.01_7.txt 2>&1 &
