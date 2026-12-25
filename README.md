# 数据分析方法 · 四次课堂实验

本仓库整理了《数据分析方法》课程的四次实验。前两次实验使用同一份 Titanic 乘客数据，第三次实验研究类别不均衡的图像分类，第四次实验预测变压器未来 96 小时的油温。

## 实验内容

| 实验 | 主要方法 | 实验结果 |
| --- | --- | --- |
| 一 · Titanic 数据清洗与逻辑回归 | 比较批量、随机和小批量梯度下降，融合三组预测概率 | 平台准确率 82.51% |
| 二 · Titanic 近邻分类与神经网络 | 比较四种邻居数和四种学习率，用 NumPy 实现神经网络 | 测试准确率最高为 KNN 78.70%、神经网络 80.72% |
| 三 · 长尾图像分类 | 微调 ResNet32、ResNet44 和 ResNet56，融合多轮预测并校准类别概率 | 原提交的平台 Macro-F1 为 0.5682 |
| 四 · 变压器油温预测 | 根据每条样本的 168 小时运行计划，按模式选择滞后时间并递推油温 | 本地独立评估 MAE 为 0.61099 |

## 运行方法

使用 Python 3.12。在仓库根目录执行以下命令安装依赖。

```bash
python -m pip install -r requirements.txt
```

课程数据与预训练权重需在本地准备。各实验可单独运行，默认将结果写入各自的目录。

| 目录 | 运行命令 | 主要结果 |
| --- | --- | --- |
| lab01_logistic | `python lab01_logistic/titanic_logistic_regression.py` | 清洗表、损失曲线、交叉验证与 submit.txt |
| lab02_knn_ann | `python lab02_knn_ann/titanic_experiment_core.py` | KNN、手写神经网络的准确率与曲线 |
| lab03_images | `python lab03_images/classify.py` | 五折预测、Macro-F1 与 submission_rebuilt.csv |
| lab04_oil | `python lab04_oil/forecast.py` | 验证指标、独立评估与 UTF-8 submission.csv |

## 输入文件

### 实验一、二 · Titanic

在 `lab01_logistic/` 和 `lab02_knn_ann/` 中各放一份 `titanic_student_train_polluted.csv` 和 `titanic_student_test_polluted.csv`。运行实验二前，按脚本中的 `TRUTH_PATH` 配置本地评估标签，确保标签顺序与测试集一致。

### 实验三 · 长尾图像分类

将学生包解压到 `lab03_images/`，使 `train.csv`、`sample_submission.csv`、`train/` 和 `test/` 与 `classify.py` 位于同一目录。每张图片的文件名为对应的 `image_id` 加上 `.png`。

将 CIFAR-10 预训练权重 `cifar10_resnet32.pt`、`cifar10_resnet44.pt` 和 `cifar10_resnet56.pt` 放在 `lab03_images/models/`。训练前可运行以下命令检查权重能否加载并完成前向计算。

```bash
python lab03_images/classify.py --check
```

当前脚本根据实验记录重建。运行后会输出五折交叉验证结果，并将测试集预测保存为 `submission_rebuilt.csv`。表中的平台成绩对应原始提交文件。

### 实验四 · 变压器油温预测

将 `train_x.npy`、`train_y.npy`、`test_x.npy` 和 `sample_submission.csv` 放入 `lab04_oil/学生包/`。脚本以种子 2026 划分训练、验证和独立评估数据，最后用全部训练记录重新拟合。生成的 `submission.csv` 保留模板表头和编号，每条样本输出 96 个预测值。

