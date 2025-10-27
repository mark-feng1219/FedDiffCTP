import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

"""
绘制交通速度的核密度图
"""
def draw_speed_density(city_list):
    for city in city_list:
        path = '../Data/' + city + "/"
        data_path = path + 'dataset.npy'
        dataset = np.load(data_path)
        speed = dataset[..., 0]
        sns.kdeplot(speed[:, 0], label=city)
    plt.xlabel('Speed')
    plt.legend()
    plt.show()

"""
统计数据集的均值和方差
"""
def calculate_mean_std(city_list):
    for city in city_list:
        path = '../Data/' + city + "/"
        data_path = path + 'dataset.npy'
        dataset = np.load(data_path)
        speed = dataset[..., 0]
        print('城市：', city)
        print('均值：', np.mean(speed))
        print('方差：', np.std(speed))

if __name__ == '__main__':
    city_list = ['metr-la', 'pems-bay', 'chengdu', 'shenzhen']
    draw_speed_density(city_list)
    calculate_mean_std(city_list)
