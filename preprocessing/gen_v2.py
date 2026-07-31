import csv
import os
import numpy as np
import torch
import random
import math

train_path = '/data/BRATS2023_Training_none_npy/'
train_file1 = "/data/BRATS2023_Training_none_npy/Client_1_num23.txt"
train_file2 = "/data/BRATS2023_Training_none_npy/Client_2_num23.txt"
train_file3 = "/data/BRATS2023_Training_none_npy/Client_3_num23.txt"
train_file4 = "/data/BRATS2023_Training_none_npy/Client_4_num23.txt"
train_file5 = "/data/BRATS2023_Training_none_npy/Client_5_num23.txt"
train_file6 = "/data/BRATS2023_Training_none_npy/Client_6_num23.txt"
train_file7 = "/data/BRATS2023_Training_none_npy/Client_7_num23.txt"
train_file8 = "/data/BRATS2023_Training_none_npy/Client_8_num23.txt"
train_file9 = "/data/BRATS2023_Training_none_npy/Client_9_num23.txt"
train_file10 = "/data/BRATS2023_Training_none_npy/Client_10_num23.txt"
train_file11 = "/data/BRATS2023_Training_none_npy/Client_11_num23.txt"
train_file12 = "/data/BRATS2023_Training_none_npy/Client_12_num23.txt"
train_file13 = "/data/BRATS2023_Training_none_npy/Client_13_num23.txt"
train_file14 = "/data/BRATS2023_Training_none_npy/Client_14_num23.txt"
train_file15 = "/data/BRATS2023_Training_none_npy/Client_15_num23.txt"
train_file16 = "/data/BRATS2023_Training_none_npy/Client_16_num23.txt"
train_file17 = "/data/BRATS2023_Training_none_npy/Client_17_num23.txt"
train_file18 = "/data/BRATS2023_Training_none_npy/Client_18_num23.txt"
train_file19 = "/data/BRATS2023_Training_none_npy/Client_19_num23.txt"
train_file20 = "/data/BRATS2023_Training_none_npy/Client_20_num23.txt"
train_file21 = "/data/BRATS2023_Training_none_npy/Client_21_num23.txt"
train_file22 = "/data/BRATS2023_Training_none_npy/Client_22_num23.txt"
train_file23 = "/data/BRATS2023_Training_none_npy/Client_23_num23.txt"

split_path = '/data/BRATS2023_Training_none_npy/brats_split'
# train_path = '/data/ISLES2022_Training_none_npy/'
# train_file1 = "/data/ISLES2022_Training_none_npy/Client_1_num4.txt"
# train_file2 = "/data/ISLES2022_Training_none_npy/Client_2_num4.txt"
# train_file3 = "/data/ISLES2022_Training_none_npy/Client_3_num4.txt"
# train_file4 = "/data/ISLES2022_Training_none_npy/Client_4_num4.txt"
# split_path = '/data/ISLES2022_Training_none_npy/brats_split'
os.makedirs(split_path, exist_ok=True)
csv_name1 = os.path.join(split_path, 'Brats2023_Client_1num23_alpha0.1_8531_mode8531.csv')
csv_name2 = os.path.join(split_path, 'Brats2023_Client_2num23_alpha0.1_8531_mode8531.csv')
csv_name3 = os.path.join(split_path, 'Brats2023_Client_3num23_alpha0.1_8531_mode8531.csv')
csv_name4 = os.path.join(split_path, 'Brats2023_Client_4num23_alpha0.1_8531_mode8531.csv')
csv_name5 = os.path.join(split_path, 'Brats2023_Client_5num23_alpha0.1_8531_mode8531.csv')
csv_name6 = os.path.join(split_path, 'Brats2023_Client_6num23_alpha0.1_8531_mode8531.csv')
csv_name7 = os.path.join(split_path, 'Brats2023_Client_7num23_alpha0.1_8531_mode8531.csv')
csv_name8 = os.path.join(split_path, 'Brats2023_Client_8num23_alpha0.1_8531_mode8531.csv')
csv_name9 = os.path.join(split_path, 'Brats2023_Client_9num23_alpha0.1_8531_mode8531.csv')
csv_name10 = os.path.join(split_path, 'Brats2023_Client_10num23_alpha0.1_8531_mode8531.csv')
csv_name11 = os.path.join(split_path, 'Brats2023_Client_11num23_alpha0.1_8531_mode8531.csv')
csv_name12 = os.path.join(split_path, 'Brats2023_Client_12num23_alpha0.1_8531_mode8531.csv')
csv_name13 = os.path.join(split_path, 'Brats2023_Client_13num23_alpha0.1_8531_mode8531.csv')
csv_name14 = os.path.join(split_path, 'Brats2023_Client_14num23_alpha0.1_8531_mode8531.csv')
csv_name15 = os.path.join(split_path, 'Brats2023_Client_15num23_alpha0.1_8531_mode8531.csv')
csv_name16 = os.path.join(split_path, 'Brats2023_Client_16num23_alpha0.1_8531_mode8531.csv')
csv_name17 = os.path.join(split_path, 'Brats2023_Client_17num23_alpha0.1_8531_mode8531.csv')
csv_name18 = os.path.join(split_path, 'Brats2023_Client_18num23_alpha0.1_8531_mode8531.csv')
csv_name19 = os.path.join(split_path, 'Brats2023_Client_19num23_alpha0.1_8531_mode8531.csv')
csv_name20 = os.path.join(split_path, 'Brats2023_Client_20num23_alpha0.1_8531_mode8531.csv')
csv_name21 = os.path.join(split_path, 'Brats2023_Client_21num23_alpha0.1_8531_mode8531.csv')
csv_name22 = os.path.join(split_path, 'Brats2023_Client_22num23_alpha0.1_8531_mode8531.csv')
csv_name23 = os.path.join(split_path, 'Brats2023_Client_23num23_alpha0.1_8531_mode8531.csv')

# csv_name1 = os.path.join(split_path, 'Brats2020_Client_1num4_alpha1_852_mode852.csv')
# csv_name2 = os.path.join(split_path, 'Brats2020_Client_2num4_alpha1_852_mode852.csv')
# csv_name3 = os.path.join(split_path, 'Brats2020_Client_3num4_alpha1_852_mode852.csv')
# csv_name4 = os.path.join(split_path, 'Brats2020_Client_4num4_alpha1_852_mode852.csv')

alpha = 0.5
## set_seed
seed = 2986
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)
np.random.seed(seed)

with open(train_file1, 'r') as f:
    datalist1 = [i.strip() for i in f.readlines()]
datalist1.sort()
with open(train_file2, 'r') as f:
    datalist2 = [i.strip() for i in f.readlines()]
datalist2.sort()
with open(train_file3, 'r') as f:
    datalist3 = [i.strip() for i in f.readlines()]
datalist3.sort()
with open(train_file4, 'r') as f:
    datalist4 = [i.strip() for i in f.readlines()]
datalist4.sort()
with open(train_file5, 'r') as f:
    datalist5 = [i.strip() for i in f.readlines()]
datalist5.sort()
with open(train_file6, 'r') as f:
    datalist6 = [i.strip() for i in f.readlines()]
datalist6.sort()
with open(train_file7, 'r') as f:
    datalist7 = [i.strip() for i in f.readlines()]
datalist7.sort()
with open(train_file8, 'r') as f:
    datalist8 = [i.strip() for i in f.readlines()]
datalist8.sort()
with open(train_file9, 'r') as f:
    datalist9 = [i.strip() for i in f.readlines()]
datalist9.sort()
with open(train_file10, 'r') as f:
    datalist10 = [i.strip() for i in f.readlines()]
datalist10.sort()
with open(train_file11, 'r') as f:
    datalist11 = [i.strip() for i in f.readlines()]
datalist11.sort()
with open(train_file12, 'r') as f:
    datalist12 = [i.strip() for i in f.readlines()]
datalist12.sort()
with open(train_file13, 'r') as f:
    datalist13 = [i.strip() for i in f.readlines()]
datalist13.sort()
with open(train_file14, 'r') as f:
    datalist14 = [i.strip() for i in f.readlines()]
datalist14.sort()
with open(train_file15, 'r') as f:
    datalist15 = [i.strip() for i in f.readlines()]
datalist15.sort()
with open(train_file16, 'r') as f:
    datalist16 = [i.strip() for i in f.readlines()]
datalist16.sort()
with open(train_file17, 'r') as f:
    datalist17 = [i.strip() for i in f.readlines()]
datalist17.sort()
with open(train_file18, 'r') as f:
    datalist18 = [i.strip() for i in f.readlines()]
datalist18.sort()
with open(train_file19, 'r') as f:
    datalist19 = [i.strip() for i in f.readlines()]
datalist19.sort()
with open(train_file20, 'r') as f:
    datalist20 = [i.strip() for i in f.readlines()]
datalist20.sort()
with open(train_file21, 'r') as f:
    datalist21 = [i.strip() for i in f.readlines()]
datalist21.sort()
with open(train_file22, 'r') as f:
    datalist22 = [i.strip() for i in f.readlines()]
datalist22.sort()
with open(train_file23, 'r') as f:
    datalist23 = [i.strip() for i in f.readlines()]
datalist23.sort()


img_max1 = len(datalist1)
img_max2 = len(datalist2)
img_max3 = len(datalist3)
img_max4 = len(datalist4)
img_max5 = len(datalist5)
img_max6 = len(datalist6)
img_max7 = len(datalist7)
img_max8 = len(datalist8)
img_max9 = len(datalist9)
img_max10 = len(datalist10)
img_max11 = len(datalist11)
img_max12 = len(datalist12)
img_max13 = len(datalist13)
img_max14 = len(datalist14)
img_max15 = len(datalist15)
img_max16 = len(datalist16)
img_max17 = len(datalist17)
img_max18 = len(datalist18)
img_max19 = len(datalist19)
img_max20 = len(datalist20)
img_max21 = len(datalist21)
img_max22 = len(datalist22)
img_max23 = len(datalist23)

img_num_per_cls = [0 for i in range(15)]

def sample_integer_vector(dim, total_sum, alpha):
    """
    使用 Dirichlet-Multinomial 方式生成一个整数向量：
    - dim: 向量维度
    - total_sum: 元素和（如 55 或 54）
    - alpha: Dirichlet 参数（控制稀疏/平滑），默认全1（均匀）
    """
    alpha_ = np.ones(dim) * alpha
    # 狄利克雷分布采样概率向量
    p = np.random.dirichlet(alpha_)
    # 多项式采样保证整数并且和为 total_sum
    vec = np.random.multinomial(total_sum, p)
    return vec

# # === 生成 4 个向量 ===
# dim = 15
# vectors = []
# # 前三个和为 55
# for _ in range(3):
#     vectors.append(sample_integer_vector(dim, 55, alpha))
# # 最后一个和为 54
# vectors.append(sample_integer_vector(dim, 54, alpha))
# # 打印结果和验证
# for i, v in enumerate(vectors):
#     print(f"Vector {i+1}: {v.tolist()}, sum={v.sum()}")

# ratio = (6, 5, 4, 3) t1 t1c t2 flair, alpha=1
# vectors = [[21, 10,  6,  3,  3,  8,  0,  3,  0,  0,  0,  0,  0,  1,  0],
#            [16,  2, 33,  1,  1,  0,  0,  2,  0,  0,  0,  0,  0,  0,  0],
#            [ 0, 27,  8, 11,  2,  3,  0,  3,  0,  0,  0,  0,  0,  1,  0],
#            [ 5,  4,  9, 12,  0,  4,  3,  2,  3,  6,  3,  2,  1,  0,  0]]
# ratio=8531,alpha=1
# vectors = [[21, 10,  6,  3,  3,  8,  0 , 3,  0,  0,  0,  0,  0 , 1 , 0],
# [16 , 2, 33 , 1 , 1,  0 , 0 , 2,  0 , 0  ,0,  0 , 0,  0,  0],
# [ 0 ,27 , 8 ,11 , 2 , 3 , 0 , 3 , 0 , 0  ,0 , 0 , 0 , 1 , 0],
# [ 5 , 4 , 9 ,12 , 0 , 4 , 3 , 2 , 3 , 6 , 3 , 2 , 1 , 0 , 0]]
# 1:2:3:4=8:5:3:1,ratio=8531,alpha=1brats2021
# vectors = [[ 0,  2, 46,  0,  5,  0,  0,  0,  0, 0 , 0 , 0,  2,  0,  0],
# [ 0, 10,  7,  0,  1, 18,  0,  1,  0,  0,  3,  0,  0,  7,  8],
# [ 0,  2, 27,  0,  2,  4,  0,  4,  0,  0 , 0,  3 , 1 ,12 , 0],
# [ 0,  2,  7,  0,  4, 20,  0,  5,  0,  0,  0,  1,  0, 10,  5]]
# # 1:2:3:4=8:5:3:1,ratio=8531,alpha=1brats2023
# vectors = [[ 0,  7, 62,  0, 31, 98,  0, 15,  0,  0,  0,  0,  6,  0,  0],
# [ 0, 39, 14,  0, 14, 23,  0, 10,  0,  0,  9,  1,  4, 54, 51],
# [  0,  10, 126,   0,   0,   9,   0,   8,   0,   0,   5,   1,   2,  58,   0],
# [  0 ,  9 ,145 ,  0 ,  0 , 38 ,  0 , 12 ,  0 ,  0 ,  0,  12,   3,   0,   0]]
# # 1:2:3:4=8:5:3:1,ratio=1358,alpha=1brats2023
# vectors = [[13,  0,  0, 32,  2,  0,  0,  0, 99,  5, 11, 11, 28,  7, 11],
# [ 27,   0,   0, 178,   0,   0,   0,   0,  14,   0,   0,   0,   0,   0,   0],
# [24,  0,  0, 84,  3,  0,  0,  0,  8, 36,  0,  2, 62,  0,  0],
# [ 2,  0,  0, 52, 39,  0,  0,  0, 47,  5,  3,  1, 22,  8, 40]]
# # 1:2:3:4=8:5:3:1,ratio=5555,alpha=1brats2023
# vectors =[[71, 57, 26, 12,  1,  0,  7, 17, 13, 10,  0,  0,  5,  0,  0],
# [ 8, 30,  3, 56, 23,  2,  1,  5,  3,  4,  7, 15,  7, 24, 31],
# [ 6, 14, 44, 22, 18, 23, 23, 10,  5, 24, 10, 11,  4,  0,  5],
# [18,  1, 31, 13,  5, 14, 16, 11, 17,  6, 21, 13, 23, 15, 15]]
# # 1:2:3:4=8:5:3:1,ratio=5555,alpha=1brats2020
# vectors =[[ 7,  6,  6,  3,  6, 10,  2,  2,  3,  2,  7,  0,  1,  0,  0],
# [ 1, 10,  0, 17,  0,  0,  7,  1,  1,  4,  0,  7,  7,  0,  0],
# [ 0,  9,  4,  4,  5,  1,  1,  0,  5,  1,  2,  0,  0, 10, 13],
# [18,  0, 16,  2,  2,  0,  3,  5,  1,  2,  0,  3,  2,  0,  0]]
# # 1:2:3:4=8:5:3:1,ratio=1358,alpha=1brats2020
# vectors =[[ 2,  0,  0, 10,  4,  0,  0,  0,  3,  6,  2,  3, 25,  0,  0],
# [ 6,  0,  0, 46,  0,  0,  0,  0,  3,  0,  0,  0,  0,  0,  0],
# [ 8,  0,  0, 18,  5,  0,  0,  0, 24,  0,  0,  0,  0,  0,  0],
# [ 1,  0,  0, 12,  2,  0,  0,  0, 11,  6,  1,  1,  4,  3, 13]]
# # # 1:2:3:4=8:5:3:1,ratio=8531,alpha=0.5,client=8 brats2023
# vectors =[[ 0,  4,  1,  0,  7,  9,  0,  1,  0,  0, 12,  0,  3, 29, 44],
# [ 0, 23,  3,  0,  0, 24,  0, 18,  0,  0,  0,  2,  0, 40,  0],
# [ 0,  0, 99,  0,  3,  0,  0,  0,  0,  0,  0,  0,  8,  0,  0],
# [ 0,  0, 51,  0, 13, 23,  0, 11,  0,  0,  0, 12,  0,  0,  0],
# [ 0 , 9, 46,  0,  8, 37,  0,  7,  0,  0,  0,  0,  2,  0,  0],
# [ 0 , 0 , 6 , 0 , 7 ,73 , 0 , 8 , 0 , 0 , 0 , 0 , 0 , 8 , 7],
# [ 0, 28, 73,  0,  7,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0],
# [ 0,  1, 68,  0,  0,  2,  0,  0,  0,  0,  2,  0,  1, 35,  0]]
# # # 1:2:3:4=8:5:3:1,ratio=5555,alpha=0.5,client=8 brats2023
# vectors =[[12,  0, 26,  6,  0, 19,  0, 11,  7,  4,  0, 22,  3,  0,  0],
# [70,  0,  0, 36,  0,  0,  0,  0,  4,  0,  0,  0,  0,  0,  0],
# [ 0,  0, 14,  0,  3, 13,  1,  4,  0, 25, 16,  1, 11, 22,  0],
# [ 4, 18, 30,  0,  3,  7,  0, 13,  1,  0, 22,  3,  9,  0,  0],
# [ 9, 28, 29, 14,  0,  0,  0,  0, 19,  0,  0,  0, 10,  0,  0],
# [ 2, 11,  0,  0, 33,  0, 36, 12,  1,  6,  0,  7,  1,  0,  0],
# [ 2 ,45,  0, 46,  4,  0,  0,  0,  6,  6,  0,  0,  0,  0,  0],
# [ 4,  0,  5,  1,  4,  0, 10,  3,  0,  3,  0,  6,  5, 17, 51]]
# # # 1:2:3:4=8:5:3:1,ratio=1358,alpha=0.5,client=8 brats2023
# vectors =[[ 1,  0,  0, 35,  0,  0,  0,  0, 74,  0,  0,  0,  0,  0,  0],
# [  0,   0,   0, 110,   0,   0,   0,   0,   0,   0 ,  0 ,  0 ,  0,   0,   0],
# [40,  0 , 0,  5,  1,  0,  0,  0, 18, 27,  4,  0, 12,  3,  0],
# [ 1,  0,  0,  0, 23,  0,  0,  0,  5,  5,  5,  6, 14,  2, 49],
# [ 0,  0,  0, 83,  1,  0,  0,  0,  0,  0,  5,  8,  0, 10,  2],
# [ 0,  0,  0,  0 ,19,  0,  0,  0,  0,  4,  0,  0, 86,  0,  0],
# [  0,   0,   0, 109,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0],
# [24,  0,  0,  4,  0,  0,  0,  0, 71, 10,  0,  0,  0,  0,  0]]
# # # 1:2:3:4=8:5:3:1,ratio=8531,alpha=0.5,client=5 brats2023
# vectors =[[  0,  12, 298,   0,   4 , 14 ,  0,  29,   0,   0 ,  6 , 10  , 0,  86 , 52],
# [  0 , 41 , 40  , 0,  15, 180  , 0 , 23 ,  0  , 0 , 10 ,  6 , 16 , 43  , 8],
# [ 0 , 1, 29,  0 ,17,  0 , 0 , 0 , 0,  0,  0,  0,  0,  0,  0],
# [ 0 , 0, 28 , 0 , 6 , 0,  0 , 0  ,0,  0,  0,  0,  1,  0,  0],
# [ 0 ,21 , 5 , 0,  9 , 0,  0 , 0  ,0,  0,  0,  0,  0,  0,  0]]
# # # 1:2:3:4=8:5:3:1,ratio=5555,alpha=0.5,client=5 brats2023
# vectors =[[ 0,  0, 86, 17,  1, 43, 61, 45, 30,  2, 45, 44, 33, 44, 60],
# [ 75, 105,  33,  65,  60,   0,   0,   0,   0,  32,   0,   0,  12,   0,   0],
# [ 9, 14,  0,  1,  0,  0,  0,  0, 13, 10,  0,  0,  0,  0,  0],
# [35,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
# [ 0,  0,  0, 35,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]]
# # # 1:2:3:4=8:5:3:1,ratio=1358,alpha=0.5,client=5 brats2023
# vectors =[[  2,   0,   0,  69,  52,   0,   0,   0, 131,  19,  17,  16, 129,  16,  60],
# [ 58,   0,   0, 288,   0,   0,   0,   0,   4,  32,   0,   0,   0,   0,   0],
# [12,  0,  0,  8,  0,  0,  0,  0, 27,  0,  0,  0,  0,  0,  0],
# [ 3,  0,  0,  0,  0,  0,  0,  0, 32,  0,  0,  0,  0,  0,  0],
# [ 0,  0,  0, 35,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0]]
# # # 1:2:3:4=8:5:3:1,ratio=1358,alpha=0.1,client=23 brats2023
# vectors =[[  0,   0,   0, 188,   0,   0,   0,   0,   0,   0,  14,  10, 112,  15,  19],
# [0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [ 0,  0,  0 ,24,  0,  0,  0,  0, 15,  0,  0,  0,  0,  0,  0],
# [ 0,  0,  0, 15,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
# [ 0,  0,  0, 25,  0,  0,  0,  0,  0,  0,  0,  0,  0 , 0,  0],
# [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
# [3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [0, 0, 0 ,4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [ 0,  0,  0, 12,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
# [0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [ 0,  0,  0,  0,  0,  0,  0,  0, 25,  0,  0,  0,  0,  0,  0],
# [0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0],
# [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [ 0,  0,  0,  0,  0,  0,  0,  0, 13,  0,  0,  0,  0,  0,  0],
# [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [61,  0,  0,  0, 43,  0,  0,  0, 96, 33,  0,  3,  0,  0, 32],
# [0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# [ 0,  0,  0, 21,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0],
# [ 2,  0,  0,  1,  0,  0,  0,  0, 19,  8,  0,  0,  0,  0,  0],
# [0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0 ,0 ,0],
# [0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
#  # 1:2:3:4=8:5:3:1,ratio=5555,alpha=0.1,client=23 brats2023
# vectors = [
#     [51, 0, 83, 2, 17, 19, 47, 37, 6, 28, 8, 39, 21, 0, 0],
#     [1, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 29, 0, 0, 0, 0, 7, 0, 0, 3, 0, 0],
#     [0, 0, 0, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 5, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0],
#     [0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [8, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 21, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0],
#     [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 4, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0],
#     [13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [7, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [1, 99, 0, 0, 1, 20, 0, 6, 4, 5, 30, 0, 12, 39, 51],
#     [0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [9, 0, 0, 0, 0, 0, 0, 0, 21, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#     [0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
# ]

# 1:2:3:4=8:5:3:1,ratio=8531,alpha=0.1,client=23 brats2023
vectors = [
    [0, 0, 261, 0, 20, 0, 0, 17, 0, 0, 14, 2, 3, 41, 0],
    [0, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0],
    [0, 0, 39, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 8, 0, 0, 0, 0, 0, 17, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 1, 4, 0, 0, 0, 0, 0, 0, 2, 0, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2],
    [0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
    [0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 24, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
    [0, 0, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 11, 0, 2, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 1, 144, 0, 0, 0, 0, 0, 0, 3, 71, 49],
    [0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 21, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 10, 9, 0, 0, 0, 0, 0, 11, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0],
    [0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
]


def allocate_names_by_vector(name_list, vector):
    """
    根据 vector 的整数配额，从 name_list 无放回抽取对应数量的元素。
    name_list: list[str], 长度与 vector 总和相同
    vector: np.array or list[int], 长度=15
    返回: 长度=15 的列表，每个位置是抽取的 name 子列表
    """
    # 打乱顺序（防止偏差）
    names = name_list.copy()
    random.shuffle(names)

    result = []
    idx = 0
    for count in vector:
        slice_part = names[idx : idx + count]
        result.append(slice_part)
        idx += count
    return result

alloc1 = allocate_names_by_vector(datalist1, vectors[0])
file = open(csv_name1, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc1:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc2 = allocate_names_by_vector(datalist2, vectors[1])
file = open(csv_name2, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc2:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()


alloc3 = allocate_names_by_vector(datalist3, vectors[2])
file = open(csv_name3, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc3:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc4 = allocate_names_by_vector(datalist4, vectors[3])
file = open(csv_name4, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc4:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc5 = allocate_names_by_vector(datalist5, vectors[4])
file = open(csv_name5, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc5:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc6 = allocate_names_by_vector(datalist6, vectors[5])
file = open(csv_name6, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc6:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc7 = allocate_names_by_vector(datalist7, vectors[6])
file = open(csv_name7, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc7:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc8 = allocate_names_by_vector(datalist8, vectors[7])
file = open(csv_name8, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc8:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc9 = allocate_names_by_vector(datalist9, vectors[8])
file = open(csv_name9, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc9:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc10 = allocate_names_by_vector(datalist10, vectors[9])
file = open(csv_name10, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc10:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc11 = allocate_names_by_vector(datalist11, vectors[10])
file = open(csv_name11, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc11:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc12 = allocate_names_by_vector(datalist12, vectors[11])
file = open(csv_name12, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc12:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc13 = allocate_names_by_vector(datalist13, vectors[12])
file = open(csv_name13, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc13:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc14 = allocate_names_by_vector(datalist14, vectors[13])
file = open(csv_name14, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc14:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc15 = allocate_names_by_vector(datalist15, vectors[14])
file = open(csv_name15, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc15:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc16 = allocate_names_by_vector(datalist16, vectors[15])
file = open(csv_name16, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc16:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc17 = allocate_names_by_vector(datalist17, vectors[16])
file = open(csv_name17, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc17:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc18 = allocate_names_by_vector(datalist18, vectors[17])
file = open(csv_name18, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc18:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc19 = allocate_names_by_vector(datalist19, vectors[18])
file = open(csv_name19, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc19:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc20 = allocate_names_by_vector(datalist20, vectors[19])
file = open(csv_name20, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc20:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc21 = allocate_names_by_vector(datalist21, vectors[20])
file = open(csv_name21, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc21:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc22 = allocate_names_by_vector(datalist22, vectors[21])
file = open(csv_name22, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc22:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()

alloc23 = allocate_names_by_vector(datalist23, vectors[22])
file = open(csv_name23, "a+")
csv_writer = csv.writer(file)
csv_writer.writerow(['data_name', 'mask_id', 'mask', 'pos_mask_ids'])  ## possible mask id (after-moddrop)
index = -1
for i in alloc23:
    index += 1
    for name in i:
        if index == 2:
            mask = [False, False, True, False]
            pos_index = [2]
        elif index == 1:
            mask = [False, True, False, False]
            pos_index = [1]
        elif index == 3:
            mask = [True, False, False, False]
            pos_index = [3]
        elif index == 0:
            mask = [False, False, False, True]
            pos_index = [0]
        elif index == 5:
            mask = [False, True, True, False]
            pos_index = [1, 2, 5]
        elif index == 6:
            mask = [True, False, True, False]
            pos_index = [2, 3, 6]
        elif index == 7:
            mask = [False, False, True, True]
            pos_index = [0, 2, 7]
        elif index == 9:
            mask = [True, True, False, False]
            pos_index = [1, 3, 9]
        elif index == 4:
            mask = [False, True, False, True]
            pos_index = [0, 1, 4]
        elif index == 8:
            mask = [True, False, False, True]
            pos_index = [0, 3, 8]
        elif index == 10:
            mask = [True, True, True, False]
            pos_index = [1, 2, 3, 5, 6, 9, 10]
        elif index == 13:
            mask = [False, True, True, True]
            pos_index = [0, 1, 2, 4, 5, 7, 13]
        elif index == 11:
            mask = [True, False, True, True]
            pos_index = [0, 2, 3, 6, 7, 8, 11]
        elif index == 12:
            mask = [True, True, False, True]
            pos_index = [0, 1, 3, 4, 8, 9, 12]
        elif index == 14:
            mask = [True, True, True, True]
            pos_index = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        csv_writer = csv.writer(file)
        csv_writer.writerow([name, index, mask, pos_index])
file.close()