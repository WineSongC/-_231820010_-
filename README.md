# Wordle玩家表现预测系统

基于深度学习的Wordle游戏玩家表现预测模型，使用LSTM和Transformer架构。

## 项目特点

- **多源数据融合**: 结合时序数据、文本特征、游戏结果统计
- **深度学习模型**: LSTM + Attention机制，Transformer对比
- **完整流程**: 数据预处理 → 特征工程 → 模型训练 → 可视化分析
- **可解释性**: 注意力机制提供模型决策洞察

## 快速开始

- 安装依赖:

```bash
pip install -r requirements.txt
```

- 数据探索:

```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

- 训练模型:

```bash
python train.py
```

- 进行预测:

```bash
python predict.py --word EERIE --date 2023-03-01
```

- 运行完整管道并生成可视化（训练、评估、dashboard）:

```bash
python run_pipeline.py --model lstm --visualize
```

模型架构
LSTM + Attention: 双向LSTM配合多头注意力机制
特征融合: 时序特征 + 单词特征 + 时间特征
多任务输出: 预测7个类别的概率分布

评估指标
KL散度 (主要损失函数)
平均绝对误差 (MAE)
决定系数 (R²)
自定义Wordle损失函数

结果可视化
训练过程曲线
预测vs真实值对比
注意力热力图
交互式预测图表


## 项目特色

1. **多源数据融合**: 整合了时序游戏数据、单词文本特征、时间特征和统计特征
2. **先进的深度学习架构**: LSTM+Attention和Transformer双模型对比
3. **完整的MLOps流程**: 从数据探索到模型部署的完整生命周期
4. **可解释性分析**: 通过注意力机制理解模型决策过程
5. **专业的可视化**: 静态和交互式图表全面展示分析结果

这个项目框架提供了完整的Wordle预测解决方案，您可以根据需要进一步扩展和优化各个模块。
