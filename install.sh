# CUDA--12.4
conda install -y tqdm scikit-learn numpy pandas matplotlib
conda install -y pytorch=2.5.0 -c pytorch
pip install --no-index torch_cluster -f https://data.pyg.org/whl/torch-2.5.0%2Bcu124.html
pip install --no-index torch_scatter -f https://data.pyg.org/whl/torch-2.5.0%2Bcu124.html
pip install --no-index torch_sparse -f https://data.pyg.org/whl/torch-2.5.0%2Bcu124.html
pip install torch_geometric -i https://mirrors.aliyun.com/pypi/simple
