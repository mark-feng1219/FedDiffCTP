# Setup  

This is the original PyTorch implementation of FedDiffCTP in the following paper:
FedDiffCTP: Diffusion Model Driven Spatio-Temporal Federated Learning for Cross-City Traffic Prediction

## Environment Information  
- Operating System: Ubuntu-22.04
- Graphics Card Type：RTX 3090
- Graphics Card Driver：570.195.03

## Environment Construct
```
conda create -n FL_CrossCity "python=3.11"
conda activate FL_CrossCity
bash install.sh
```

## Datasets

Data can be downloaded from here:

https://github.com/RobinLu1209/ST-GFSL

## Experiments

### Main Experiments
`Experiment_cmd/exp_main.sh`contains all commands used for comparison experiments.

### Ablation Experiments
`Experiment_cmd/exp_ablation.sh`contains all commands used for ablation experiments.

### Parameter Experiments
`Experiment_cmd/exp_param.sh`contains all commands used for parameter experiments.
