# PEMS-BAY
# FedDiffCTP w/o Dis
nohup python main.py --target_city pems-bay --manager FedDiffCTP_woD_Manager --hidden_dim 32 --device 0 > ./Log/pems-bay/FedDiffCTP_woD.txt 2>&1 &

# FedDiffCTP w/o Gen
nohup python main.py --target_city pems-bay --manager FedDiffCTP_woG_Manager --hidden_dim 32 --device 0 > ./Log/pems-bay/FedDiffCTP_woG.txt 2>&1 &


# METR-LA
# FedDiffCTP w/o Dis
nohup python main.py --target_city metr-la --manager FedDiffCTP_woD_Manager --hidden_dim 32 --device 0 > ./Log/metr-la/FedDiffCTP_woD.txt 2>&1 &

# FedDiffCTP w/o Gen
nohup python main.py --target_city metr-la --manager FedDiffCTP_woG_Manager --hidden_dim 32 --device 0 > ./Log/metr-la/FedDiffCTP_woG.txt 2>&1 &


# Chengdu
# FedDiffCTP w/o Dis
nohup python main.py --target_city chengdu --manager FedDiffCTP_woD_Manager --hidden_dim 64 --device 0 > ./Log/chengdu/FedDiffCTP_woD.txt 2>&1 &

# FedDiffCTP w/o Gen
nohup python main.py --target_city chengdu --manager FedDiffCTP_woG_Manager --hidden_dim 64 --device 0 > ./Log/chengdu/FedDiffCTP_woG.txt 2>&1 &


# Shenzhen
# FedDiffCTP w/o Dis
nohup python main.py --target_city shenzhen --manager FedDiffCTP_woD_Manager --hidden_dim 64 --device 0 > ./Log/shenzhen/FedDiffCTP_woD.txt 2>&1 &

# FedDiffCTP w/o Gen
nohup python main.py --target_city shenzhen --manager FedDiffCTP_woG_Manager --hidden_dim 64 --device 0 > ./Log/shenzhen/FedDiffCTP_woG.txt 2>&1 &
