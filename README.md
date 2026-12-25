# 数据分析方法 · 四次课堂实验

本仓库收录数据分析方法课程的四次实验，涵盖表格数据清洗、二分类、长尾图像分类和多步时序预测。

## 实验内容

| 实验 | 主要方法 | 评价指标 |
| --- | --- | --- |
| 一 · Titanic 数据清洗与逻辑回归 | 对比批量、随机和小批量梯度下降，分析损失曲线 | 准确率 |
| 二 · Titanic 近邻分类与神经网络 | 比较四种邻居数，用 NumPy 实现神经网络并比较四种学习率 | 准确率、Macro-F1 |
| 三 · 长尾图像分类 | 微调 ResNet32、ResNet44 和 ResNet56，融合多轮预测并校准类别概率 | 五折折外 Macro-F1 |
| 四 · 变压器油温预测 | 对每条 168 小时的运行计划独立建模，递推预测未来 96 小时的油温 | MAE |

## 运行方法

使用 Python 3.12。在仓库根目录执行 `python -m pip install -r requirements.txt`，按下方说明准备对应实验的数据，再运行表中的命令。结果保存在各实验目录中。

| 目录 | 运行命令 | 主要结果 |
| --- | --- | --- |
| lab01_logistic | `python lab01_logistic/titanic_logistic_regression.py` | 清洗表、损失曲线、交叉验证与 submit.txt |
| lab02_knn_ann | `python lab02_knn_ann/titanic_experiment_core.py` | KNN、手写神经网络的准确率与曲线 |
| lab03_images | `python lab03_images/classify.py` | 五折预测、Macro-F1 与 submission_rebuilt.csv |
| lab04_oil | `python lab04_oil/forecast.py` | 验证指标、独立评估与 UTF-8 submission.csv |

## 输入文件

1. 在实验一、二目录各放一份 `titanic_student_train_polluted.csv` 和 `titanic_student_test_polluted.csv`。实验二还需要教师发放的 `titanic_teacher_test_ground_truth.csv`，仅用于评估。
2. 实验三目录需要 `train.csv`、`sample_submission.csv`、`train/`、`test/`，图片名为 image_id 加 `.png`。在 `models/` 放入 CIFAR-10 的 `cifar10_resnet32.pt`、`cifar10_resnet44.pt` 和 `cifar10_resnet56.pt`。可先运行 `python lab03_images/classify.py --check` 检查三套权重。
3. 在 `lab04_oil/学生包/` 放入 `train_x.npy`、`train_y.npy`、`test_x.npy` 和 `sample_submission.csv`。固定种子 2026，逐样本递推，最后以全量训练数据重新估计系数。




