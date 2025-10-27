# Take the shenzhen dataset as an example

nohup python script.py > output.txt 2>&1 &

# pFedCTP
nohup python main.py --target_city shenzhen --manager pFedCTP_Manager --target_epochs 50 > ./Log/shenzhen/pFedCTP.txt 2>&1 &

# FedDiffCTP
nohup python main.py --target_city shenzhen --manager FedDiffCTP_Manager > ./Log/shenzhen/FedDiffCTP.txt 2>&1 &

# DastNet
nohup python main.py --target_city shenzhen --manager DastNet_Manager > ./Log/shenzhen/DastNet.txt 2>&1 &

# ST-GFSL
nohup python main.py --target_city shenzhen --manager STGFSL_Manager > ./Log/shenzhen/ST-GFSL.txt 2>&1 &

# GRU--TargetOnly
nohup python main.py --target_city shenzhen --manager TargetOnly_Manager --model GRU > ./Log/shenzhen/GRU_TargetOnly.txt 2>&1 &

# GRU--CrossCity
nohup python main.py --target_city shenzhen --manager CrossCity_Manager --model GRU > ./Log/shenzhen/GRU_CrossCity.txt 2>&1 &

# STGCN--TargetOnly
nohup python main.py --target_city shenzhen --manager TargetOnly_Manager --model STGCN > ./Log/shenzhen/STGCN_TargetOnly.txt 2>&1 &

# STGCN--CrossCity
nohup python main.py --target_city shenzhen --manager CrossCity_Manager --model STGCN > ./Log/shenzhen/STGCN_CrossCity.txt 2>&1 &

# DCRNN--TargetOnly
nohup python main.py --target_city shenzhen --manager TargetOnly_Manager --model DCRNN > ./Log/shenzhen/DCRNN_TargetOnly.txt 2>&1 &

# DCRNN--CrossCity
nohup python main.py --target_city shenzhen --manager CrossCity_Manager --model DCRNN > ./Log/shenzhen/DCRNN_CrossCity.txt 2>&1 &
