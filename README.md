# 数据分析方法 · 四次课堂实验

使用 Python 3.12。先在仓库根目录运行 `python -m pip install -r requirements.txt`。各实验独立运行，数据和权重由使用者在本地准备，运行时生成的结果保存在对应实验目录。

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

## 实验三的复现范围

当前脚本依据实验记录重建。原报告的 0.726 为当时的折外 Macro-F1。已检查三套权重及前向计算，当前材料缺少原图，完整重训结果待核验。颜色扰动幅度、中层池化尺寸和校准实现等细节按记录补全，重新运行时以脚本输出为准。
