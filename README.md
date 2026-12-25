# 数据分析方法 · 四次课堂实验

各实验独立运行，所需数据与预训练权重在本地准备。使用 Python 3.12，在仓库根目录安装依赖后，执行对应实验的命令。输出文件保存在各自的实验目录中。

```bash
python -m pip install -r requirements.txt
```

## 实验一 · Titanic 数据处理与逻辑回归

清洗乘客信息，构造家庭人数、人均票价和舱位等特征。用批量、随机和小批量梯度下降训练逻辑回归模型，比较损失曲线，再按 40%、30%、30% 融合三组预测概率。

**输入文件**

将以下文件放入 `lab01_logistic/` 目录。

- `titanic_student_train_polluted.csv`
- `titanic_student_test_polluted.csv`

**运行命令**

```bash
python lab01_logistic/titanic_logistic_regression.py
```

**实验结果**

脚本输出清洗后的数据表、损失曲线、交叉验证指标和 `submit.txt`。平台准确率为 **82.51%**，共判对 446 人中的 368 人。

## 实验二 · Titanic 的 KNN 与神经网络

使用 9 维特征比较 KNN 与 NumPy 手写神经网络。KNN 的邻居数取 3、5、7、11，神经网络采用 9–16–1 结构，分别以 0.1、0.01、0.001 和 0.0001 的学习率训练 1,000 轮。

**输入文件**

将以下文件放入 `lab02_knn_ann/` 目录。

- `titanic_student_train_polluted.csv`
- `titanic_student_test_polluted.csv`

运行前按脚本中的 `TRUTH_PATH` 配置本地评估标签，确保 `Survived` 列与测试集行序一致。标签用于计算测试指标。

**运行命令**

```bash
python lab02_knn_ann/titanic_experiment_core.py
```

**实验结果**

脚本输出 `knn_results.csv`、`ann_results.csv` 和对比图。KNN 在 k = 7 时测试准确率最高，为 **78.70%**。神经网络在学习率为 0.1 时测试准确率最高，为 **80.72%**。

## 实验三 · 长尾图像分类

对 10 类 32 × 32 像素的彩色图像进行分类。使用分层五折交叉验证，微调三种深度的残差网络，融合多轮预测并校准易混淆类别的概率。

**输入文件**

将学生包解压到 `lab03_images/`，使 `train.csv`、`sample_submission.csv`、`train/` 和 `test/` 与 `classify.py` 位于同一目录。每张图片的文件名为对应的 `image_id` 加上 `.png`。

将 CIFAR-10 预训练权重 `cifar10_resnet32.pt`、`cifar10_resnet44.pt` 和 `cifar10_resnet56.pt` 放在 `lab03_images/models/`。训练前可运行以下命令检查权重能否加载并完成前向计算。

```bash
python lab03_images/classify.py --check
```

**运行命令**

```bash
python lab03_images/classify.py
```

**实验结果**

原提交的平台 Macro-F1 为 **0.5682**。当前脚本依据实验记录重建，运行后输出五折验证指标，并将测试预测保存为 `submission_rebuilt.csv`。

## 实验四 · 变压器油温预测

根据每条样本的 168 小时运行计划，按模式选择负荷滞后时间，逐小时更新蓄热状态并预测未来 96 小时的油温。各样本独立计算。

**输入文件**

将 `train_x.npy`、`train_y.npy`、`test_x.npy` 和 `sample_submission.csv` 放入 `lab04_oil/学生包/`。

**运行命令**

```bash
python lab04_oil/forecast.py
```

**实验结果**

以随机种子 2026 划分数据，验证 MAE 为 **0.60866**，独立评估 MAE 为 **0.61099**。用全部训练记录重新拟合后，生成 UTF-8 编码的 `submission.csv`，保留模板表头和 3,389 个样本编号，每行输出 96 个预测值。
