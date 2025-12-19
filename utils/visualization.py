import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import plotly.graph_objects as go
from plotly.subplots import make_subplots

class TrainingVisualizer:
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    
    def plot_training_curves(self, train_losses, val_losses):
        """绘制训练和验证损失曲线"""
        plt.figure(figsize=(10, 6))
        plt.plot(train_losses, label='Training Loss', color=self.colors[0], linewidth=2)
        plt.plot(val_losses, label='Validation Loss', color=self.colors[1], linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_predictions_vs_actuals(self, predictions, targets, feature_names=None):
        """绘制预测值与真实值对比"""
        if feature_names is None:
            feature_names = ['1 try', '2 tries', '3 tries', '4 tries', '5 tries', '6 tries', 'X']
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        for i in range(7):
            ax = axes[i]
            ax.scatter(targets[:, i], predictions[:, i], alpha=0.6, color=self.colors[i])
            
            # 完美预测线
            min_val = min(targets[:, i].min(), predictions[:, i].min())
            max_val = max(targets[:, i].max(), predictions[:, i].max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
            
            ax.set_xlabel('Actual')
            ax.set_ylabel('Predicted')
            ax.set_title(f'{feature_names[i]}')
            
            # 计算指标
            mae = mean_absolute_error(targets[:, i], predictions[:, i])
            r2 = r2_score(targets[:, i], predictions[:, i])
            ax.text(0.05, 0.95, f'MAE: {mae:.3f}\nR²: {r2:.3f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 隐藏多余的子图
        for i in range(7, 8):
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('predictions_vs_actuals.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_attention_heatmap(self, attention_weights, sequence_length=30):
        """绘制注意力热力图"""
        plt.figure(figsize=(12, 8))
        
        # 取第一个样本的注意力权重
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights[0].cpu().detach().numpy()
        
        sns.heatmap(attention_weights[:sequence_length, :sequence_length], 
                   cmap='YlOrRd', annot=False, fmt='.2f')
        plt.xlabel('Key Position')
        plt.ylabel('Query Position')
        plt.title('Attention Weights Heatmap')
        plt.tight_layout()
        plt.savefig('attention_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_interactive_prediction_plot(self, dates, actuals, predictions, feature_names):
        """创建交互式预测图表"""
        fig = make_subplots(rows=4, cols=2, 
                           subplot_titles=feature_names,
                           vertical_spacing=0.08)
        
        for i, feature in enumerate(feature_names):
            row = i // 2 + 1
            col = i % 2 + 1
            
            fig.add_trace(
                go.Scatter(x=dates, y=actuals[:, i], 
                          name=f'Actual {feature}', line=dict(color='blue')),
                row=row, col=col
            )
            
            fig.add_trace(
                go.Scatter(x=dates, y=predictions[:, i], 
                          name=f'Predicted {feature}', line=dict(color='red', dash='dash')),
                row=row, col=col
            )
        
        fig.update_layout(height=1200, width=1000, title_text="Wordle Prediction Results")
        fig.write_html("interactive_predictions.html")
        # 不在脚本运行时弹出交互窗口，仅保存 HTML
        pass

class DataExplorationVisualizer:
    def __init__(self):
        self.colors = plt.cm.Set3(np.linspace(0, 1, 12))
    
    def plot_word_difficulty_analysis(self, df):
        """分析单词难度"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.ravel()
        
        # 1. 单词长度分布
        axes[0].hist(df['word_length'], bins=20, color=self.colors[0], alpha=0.7)
        axes[0].set_xlabel('Word Length')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Word Length Distribution')
        
        # 2. 元音数量 vs 成功率
        axes[1].scatter(df['vowel_count'], df['success_rate'], alpha=0.6, color=self.colors[1])
        axes[1].set_xlabel('Vowel Count')
        axes[1].set_ylabel('Success Rate')
        axes[1].set_title('Vowels vs Success Rate')
        
        # 3. 独特字母数量 vs 平均尝试次数
        axes[2].scatter(df['unique_letters'], df['avg_attempts'], alpha=0.6, color=self.colors[2])
        axes[2].set_xlabel('Unique Letters')
        axes[2].set_ylabel('Average Attempts')
        axes[2].set_title('Uniqueness vs Difficulty')
        
        # 4. 常见字母分数分布
        axes[3].hist(df['common_letters_score'], bins=20, color=self.colors[3], alpha=0.7)
        axes[3].set_xlabel('Common Letters Score')
        axes[3].set_ylabel('Frequency')
        axes[3].set_title('Common Letters Distribution')
        
        # 5. 难度分数 vs 失败率
        axes[4].scatter(df['difficulty_score'], df['7 or more tries (X)'], alpha=0.6, color=self.colors[4])
        axes[4].set_xlabel('Difficulty Score')
        axes[4].set_ylabel('Failure Rate (X)')
        axes[4].set_title('Difficulty Score vs Failure Rate')
        
        # 6. 时间趋势
        df_grouped = df.groupby('month').agg({'success_rate': 'mean', 'avg_attempts': 'mean'}).reset_index()
        axes[5].plot(df_grouped['month'], df_grouped['success_rate'], marker='o', label='Success Rate')
        axes[5].set_xlabel('Month')
        axes[5].set_ylabel('Success Rate')
        axes[5].set_title('Monthly Performance Trend')
        axes[5].legend()
        
        plt.tight_layout()
        plt.savefig('word_difficulty_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()