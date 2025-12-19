# -*- coding: utf-8 -*-
"""
Created on Thu Dec 18 19:06:29 2025

@author: 31335
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os
from matplotlib.font_manager import FontProperties

# 设置中文字体 - 尝试多种字体确保兼容性
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建输出目录
output_dir = 'prediction_visualizations'
os.makedirs(output_dir, exist_ok=True)

# 读取CSV文件
predictions_df = pd.read_csv('predictions.csv')
targets_df = pd.read_csv('targets.csv')

# 获取列名（类别）
categories = predictions_df.columns.tolist()

# 将预测值和真实值转换为百分比格式
predictions_percent = predictions_df.copy()
targets_percent = targets_df.div(targets_df.sum(axis=1), axis=0) * 100

print("=" * 70)
print("Data Loading Complete")
print(f"Predictions data shape: {predictions_df.shape}")
print(f"Targets data shape: {targets_df.shape}")
print("=" * 70)

# 1. 创建整体平均对比图
print("Generating overall average comparison chart...")
fig1, ax1 = plt.subplots(figsize=(14, 8))

# 计算所有样本的平均值
avg_predictions = predictions_percent.mean().values
avg_targets = targets_percent.mean().values

# 设置柱状图位置
x = np.arange(len(categories))
width = 0.35

# 绘制柱状图
bars1 = ax1.bar(x - width/2, avg_predictions, width, 
                label='Predictions', alpha=0.8, color='#4C72B0', edgecolor='black', linewidth=1)
bars2 = ax1.bar(x + width/2, avg_targets, width, 
                label='Actual Values', alpha=0.8, color='#DD8452', edgecolor='black', linewidth=1)

# 设置图表标题和标签
ax1.set_title('Average Predictions vs Actual Values (All Samples)', 
              fontsize=16, fontweight='bold', pad=20)
ax1.set_xlabel('Number of Tries', fontsize=13, labelpad=10)
ax1.set_ylabel('Percentage (%)', fontsize=13, labelpad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(categories, fontsize=11)
ax1.legend(fontsize=12, loc='upper right')
ax1.grid(True, alpha=0.3, linestyle='--')

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.2,
             f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

for bar in bars2:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 0.2,
             f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加平均绝对误差标注
mae_per_category = np.abs(avg_predictions - avg_targets)
for i, error in enumerate(mae_per_category):
    ax1.text(i, max(avg_predictions[i], avg_targets[i]) + 2,
             f'Δ={error:.2f}', ha='center', va='bottom', fontsize=9, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))

plt.tight_layout()
plt.savefig(f'{output_dir}/1_overall_comparison.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/1_overall_comparison.pdf', bbox_inches='tight')
plt.show()

# 2. 创建多个样本对比图
print("Generating sample comparison charts...")
sample_indices = [0, 5, 10, 15, 20, 25]  # 选择6个有代表性的样本

fig2, axes2 = plt.subplots(2, 3, figsize=(18, 12))
fig2.suptitle('Predictions vs Actual Values - Sample Comparison', 
              fontsize=18, fontweight='bold', y=1.02)

for idx, ax in enumerate(axes2.flat):
    if idx < len(sample_indices):
        sample_idx = sample_indices[idx]
        
        # 获取当前样本的预测值和真实值
        pred_values = predictions_percent.iloc[sample_idx].values
        true_values = targets_percent.iloc[sample_idx].values
        
        # 设置柱状图位置
        x = np.arange(len(categories))
        width = 0.35
        
        # 绘制柱状图
        bars1 = ax.bar(x - width/2, pred_values, width, 
                       label='Predictions', alpha=0.8, color='#4C72B0', edgecolor='black')
        bars2 = ax.bar(x + width/2, true_values, width, 
                       label='Actual', alpha=0.8, color='#DD8452', edgecolor='black')
        
        # 设置图表标题和标签
        ax.set_title(f'Sample {sample_idx + 1}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Number of Tries', fontsize=11)
        ax.set_ylabel('Percentage (%)', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=45, ha='right', fontsize=10)
        
        # 添加图例（只添加一次）
        if idx == 0:
            ax.legend(fontsize=10, loc='upper right')
        
        # 计算并显示均方误差
        mse = np.mean((pred_values - true_values) ** 2)
        ax.text(0.05, 0.95, f'MSE: {mse:.4f}', transform=ax.transAxes, 
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
        
        # 设置y轴范围
        max_value = max(max(pred_values), max(true_values))
        ax.set_ylim(0, max_value * 1.15)
        
        # 添加网格
        ax.grid(True, alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig(f'{output_dir}/2_sample_comparisons.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/2_sample_comparisons.pdf', bbox_inches='tight')
plt.show()

# 3. 创建误差分析热图
print("Generating error analysis heatmap...")
# 计算每个样本每个类别的绝对误差
absolute_errors = np.abs(predictions_percent.values - targets_percent.values)

# 计算每个类别的平均绝对误差
mae_per_category = absolute_errors.mean(axis=0)

# 创建热图数据
error_matrix = absolute_errors[:20, :]  # 只显示前20个样本的误差

fig3, (ax3, ax4) = plt.subplots(2, 1, figsize=(14, 12))

# 热图
im = ax3.imshow(error_matrix, cmap='YlOrRd', aspect='auto', interpolation='nearest')
ax3.set_title('Absolute Error Heatmap (First 20 Samples)', fontsize=16, fontweight='bold', pad=15)
ax3.set_xlabel('Number of Tries', fontsize=13, labelpad=10)
ax3.set_ylabel('Sample Index', fontsize=13, labelpad=10)
ax3.set_xticks(np.arange(len(categories)))
ax3.set_xticklabels(categories, fontsize=11)
ax3.set_yticks(np.arange(0, 20, 2))
ax3.set_yticklabels(np.arange(1, 21, 2), fontsize=10)

# 添加颜色条
cbar = plt.colorbar(im, ax=ax3, shrink=0.8)
cbar.set_label('Absolute Error (%)', fontsize=12)

# 在每个单元格中添加数值
for i in range(error_matrix.shape[0]):
    for j in range(error_matrix.shape[1]):
        if error_matrix[i, j] > 5:  # 只显示较大的误差值
            text = ax3.text(j, i, f'{error_matrix[i, j]:.1f}',
                           ha="center", va="center", color="black", fontsize=8, fontweight='bold')

# 平均绝对误差柱状图
bars = ax4.bar(categories, mae_per_category, color='#55A868', edgecolor='black', alpha=0.8)
ax4.set_title('Mean Absolute Error (MAE) by Number of Tries', 
              fontsize=16, fontweight='bold', pad=15)
ax4.set_xlabel('Number of Tries', fontsize=13, labelpad=10)
ax4.set_ylabel('Mean Absolute Error (%)', fontsize=13, labelpad=10)
ax4.set_xticklabels(categories, rotation=45, ha='right', fontsize=11)
ax4.grid(True, alpha=0.3, axis='y', linestyle='--')

# 在柱子上添加数值标签
for bar in bars:
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{height:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/3_error_analysis.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/3_error_analysis.pdf', bbox_inches='tight')
plt.show()

# 4. 创建预测vs真实散点图
print("Generating predictions vs actual scatter plots...")
fig4, axes4 = plt.subplots(2, 3, figsize=(16, 10))
fig4.suptitle('Predictions vs Actual Values (Scatter Plots)', 
              fontsize=18, fontweight='bold', y=1.02)

# 选择6个类别进行展示
categories_to_plot = categories[:6] if len(categories) >= 6 else categories

for idx, category in enumerate(categories_to_plot):
    ax = axes4.flat[idx]
    
    # 获取当前类别的预测值和真实值
    pred_vals = predictions_percent[category].values
    true_vals = targets_percent[category].values
    
    # 绘制散点图
    scatter = ax.scatter(true_vals, pred_vals, alpha=0.6, c='#4C72B0', edgecolors='black', s=50)
    
    # 绘制对角线（完美预测线）
    min_val = min(min(true_vals), min(pred_vals))
    max_val = max(max(true_vals), max(pred_vals))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=2, label='Perfect Prediction')
    
    # 设置图表标题和标签
    ax.set_title(category, fontsize=14, fontweight='bold')
    ax.set_xlabel('Actual Values (%)', fontsize=11)
    ax.set_ylabel('Predictions (%)', fontsize=11)
    
    # 添加R²值
    correlation = np.corrcoef(true_vals, pred_vals)[0, 1]
    r_squared = correlation ** 2
    ax.text(0.05, 0.95, f'R² = {r_squared:.3f}', transform=ax.transAxes, 
            fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 设置坐标轴范围
    margin = (max_val - min_val) * 0.05
    ax.set_xlim(min_val - margin, max_val + margin)
    ax.set_ylim(min_val - margin, max_val + margin)
    
    # 添加网格
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # 添加图例（只添加一次）
    if idx == 0:
        ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig(f'{output_dir}/4_prediction_vs_actual_scatter.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/4_prediction_vs_actual_scatter.pdf', bbox_inches='tight')
plt.show()

# 5. 创建误差分布图
print("Generating error distribution charts...")
errors = predictions_percent.values - targets_percent.values

fig5, axes5 = plt.subplots(2, 4, figsize=(16, 10))
fig5.suptitle('Prediction Error Distribution (Predictions - Actual)', 
              fontsize=18, fontweight='bold', y=1.02)

# 确保有足够的子图
if len(categories) > 8:
    categories_to_plot_dist = categories[:8]
else:
    categories_to_plot_dist = categories

for idx, category in enumerate(categories_to_plot_dist):
    ax = axes5.flat[idx]
    
    # 获取当前类别的误差
    category_errors = errors[:, list(categories).index(category)]
    
    # 绘制直方图
    ax.hist(category_errors, bins=15, alpha=0.7, color='#55A868', edgecolor='black', density=True)
    
    # 绘制核密度估计
    from scipy import stats
    kde = stats.gaussian_kde(category_errors)
    x_range = np.linspace(min(category_errors), max(category_errors), 100)
    ax.plot(x_range, kde(x_range), 'r-', linewidth=2, label='Density Curve')
    
    # 设置图表标题和标签
    ax.set_title(f'{category}\nError Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('Error (%)', fontsize=10)
    ax.set_ylabel('Density', fontsize=10)
    
    # 添加统计信息
    mean_error = np.mean(category_errors)
    std_error = np.std(category_errors)
    
    # 添加平均误差线
    ax.axvline(mean_error, color='blue', linestyle='--', linewidth=2, 
               label=f'Mean: {mean_error:.2f}%')
    
    # 添加0误差线
    ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)
    
    # 添加文本信息
    ax.text(0.05, 0.95, f'Mean: {mean_error:.2f}%\nStd: {std_error:.2f}%', 
            transform=ax.transAxes, fontsize=9, verticalalignment='top',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # 添加图例（只添加一次）
    if idx == 0:
        ax.legend(fontsize=8)
    
    # 添加网格
    ax.grid(True, alpha=0.2, linestyle='--')

# 如果子图数量不足，隐藏多余的子图
for idx in range(len(categories_to_plot_dist), 8):
    axes5.flat[idx].set_visible(False)

plt.tight_layout()
plt.savefig(f'{output_dir}/5_error_distributions.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/5_error_distributions.pdf', bbox_inches='tight')
plt.show()

# 6. 创建性能指标汇总表
print("Generating performance metrics summary...")
# 计算各种性能指标
mae_per_category = np.abs(errors).mean(axis=0)
rmse_per_category = np.sqrt(np.mean(errors**2, axis=0))
bias_per_category = errors.mean(axis=0)  # 偏差（预测值平均 - 真实值平均）

# 创建汇总数据框
summary_df = pd.DataFrame({
    'Category': categories,
    'Avg_Prediction': avg_predictions,
    'Avg_Actual': avg_targets,
    'Bias': bias_per_category,
    'MAE': mae_per_category,
    'RMSE': rmse_per_category
})

# 计算整体指标
overall_mae = np.abs(errors).mean()
overall_rmse = np.sqrt(np.mean(errors**2))
overall_bias = errors.mean()

print("\n" + "=" * 70)
print("Performance Metrics Summary")
print("=" * 70)
print(f"Total Samples: {len(predictions_df)}")
print(f"Total Categories: {len(categories)}")
print(f"Overall Mean Bias: {overall_bias:.4f}%")
print(f"Overall Mean Absolute Error (MAE): {overall_mae:.4f}%")
print(f"Overall Root Mean Square Error (RMSE): {overall_rmse:.4f}%")
print("\nDetailed Metrics by Category:")
print(summary_df.to_string(index=False))

# 将汇总表保存为CSV
summary_df.to_csv(f'{output_dir}/performance_summary.csv', index=False)
print(f"\nDetailed performance metrics saved to: {output_dir}/performance_summary.csv")

# 创建性能指标可视化
fig6, axes6 = plt.subplots(1, 2, figsize=(14, 6))

# MAE和RMSE对比
x = np.arange(len(categories))
width = 0.35

bars1 = axes6[0].bar(x - width/2, mae_per_category, width, label='MAE', alpha=0.8, color='#4C72B0')
bars2 = axes6[0].bar(x + width/2, rmse_per_category, width, label='RMSE', alpha=0.8, color='#DD8452')

axes6[0].set_title('MAE and RMSE by Number of Tries', fontsize=16, fontweight='bold')
axes6[0].set_xlabel('Number of Tries', fontsize=13)
axes6[0].set_ylabel('Error (%)', fontsize=13)
axes6[0].set_xticks(x)
axes6[0].set_xticklabels(categories, rotation=45, ha='right', fontsize=11)
axes6[0].legend(fontsize=12)
axes6[0].grid(True, alpha=0.3, axis='y', linestyle='--')

# 在柱子上添加数值标签
for bar in bars1:
    height = bar.get_height()
    axes6[0].text(bar.get_x() + bar.get_width()/2., height + 0.05,
                  f'{height:.2f}', ha='center', va='bottom', fontsize=9)

for bar in bars2:
    height = bar.get_height()
    axes6[0].text(bar.get_x() + bar.get_width()/2., height + 0.05,
                  f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# 偏差可视化
colors = ['red' if bias < 0 else 'green' for bias in bias_per_category]
bars3 = axes6[1].bar(categories, bias_per_category, color=colors, alpha=0.8, edgecolor='black')

axes6[1].set_title('Prediction Bias by Number of Tries (Predictions - Actual)', 
                   fontsize=16, fontweight='bold')
axes6[1].set_xlabel('Number of Tries', fontsize=13)
axes6[1].set_ylabel('Bias (%)', fontsize=13)
axes6[1].set_xticklabels(categories, rotation=45, ha='right', fontsize=11)
axes6[1].axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.5)
axes6[1].grid(True, alpha=0.3, axis='y', linestyle='--')

# 在柱子上添加数值标签
for bar in bars3:
    height = bar.get_height()
    axes6[1].text(bar.get_x() + bar.get_width()/2., height + (0.1 if height >= 0 else -0.2),
                  f'{height:.2f}', ha='center', va='bottom' if height >= 0 else 'top', 
                  fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{output_dir}/6_performance_metrics.png', dpi=300, bbox_inches='tight')
plt.savefig(f'{output_dir}/6_performance_metrics.pdf', bbox_inches='tight')
plt.show()

print("\n" + "=" * 70)
print("Visualization Complete!")
print(f"All charts saved to directory: {output_dir}/")
print("Generated files:")
for i in range(1, 7):
    print(f"  {i}_*.png/.pdf - Different comparison charts")
print(f"  performance_summary.csv - Performance metrics summary")
print("=" * 70)