import torch
import numpy as np
import pandas as pd
import yaml
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns

from utils.data_loader import WordleDataLoader
from models.lstm_model import WordleLSTMPredictor
from models.transformer_model import WordleTransformerPredictor

class ModelEvaluator:
    def __init__(self, config_path='config/config.yaml'):
        self.config_path = config_path
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_loader = WordleDataLoader(config_path)
        
        # 默认输出目录（可以在 evaluate_model 中覆盖）
        self.output_dir = os.path.join('results')
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_model(self, model_type):
        """加载指定类型的模型"""
        if model_type == 'lstm':
            model = WordleLSTMPredictor(self.config_path).to(self.device)
            model_path = 'models/best_lstm_model.pth'
        else:
            model = WordleTransformerPredictor(self.config_path).to(self.device)
            model_path = 'models/best_transformer_model.pth'
        
        try:
            model.load_state_dict(torch.load(model_path, map_location=self.device))
            model.eval()
            return model
        except FileNotFoundError:
            print(f"未找到 {model_type} 模型，请先训练模型")
            return None
    
    def evaluate_model(self, model_type, output_dir=None):
        """评估模型性能"""
        # 输出目录
        if output_dir is None:
            output_dir = os.path.join('results', model_type)
        # 如果传入了 output_dir，则按原样使用（run_pipeline 现在会传入固定目录）
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir

        model = self.load_model(model_type)
        if model is None:
            return None
        
        # 加载数据（train/val/test）以便在验证集上做校准
        _, val_loader, test_loader, _ = self.data_loader.prepare_data()

        # 优先尝试加载已保存的温度；若不存在，则在验证集上拟合并保存
        temperature = None
        try:
            import torch as _torch
            temp_path = os.path.join('models', f'temperature_{model_type}.pt')
            if os.path.exists(temp_path):
                temperature = float(_torch.load(temp_path).item())
        except Exception:
            temperature = None

        if temperature is None:
            try:
                temperature = self.fit_temperature(model, val_loader, model_type, output_dir)
                print(f"Fitted temperature on validation set: {temperature:.4f}")
            except Exception:
                temperature = 1.0
        
        all_predictions = []
        all_targets = []
        all_logits = []
        
        with torch.no_grad():
            for batch in test_loader:
                sequences = batch['sequence'].to(self.device)
                word_features = batch['word_features'].to(self.device)
                temporal_features = batch['temporal_features'].to(self.device)
                targets = batch['target'].to(self.device)
                # 模型输出为 logits（不带 softmax）
                logits, _ = model(sequences, word_features, temporal_features)
                all_logits.append(logits.cpu().numpy())
                all_targets.append(targets.cpu().numpy())
        
        logits = np.vstack(all_logits)
        # 在测试集上，我们将使用学习到的温度缩放（temperature）来校准概率分布
        if temperature is None:
            temperature = 1.0

        # 将 logits -> 概率（应用温度缩放）
        import scipy.special as sps
        scaled_logits = logits / float(temperature)
        probs = sps.softmax(scaled_logits, axis=-1) * 100.0
        predictions = probs
        targets = np.vstack(all_targets)

        # 保存原始 predictions 与 targets 到 CSV/NPZ 以便复现
        try:
            preds_path = os.path.join(self.output_dir, 'predictions.npy')
            targs_path = os.path.join(self.output_dir, 'targets.npy')
            np.save(preds_path, predictions)
            np.save(targs_path, targets)

            # 保存为可读 CSV（每列为一个类别）
            cols = ['1_try','2_tries','3_tries','4_tries','5_tries','6_tries','failed']
            pd.DataFrame(predictions, columns=cols).to_csv(os.path.join(self.output_dir, 'predictions.csv'), index=False)
            pd.DataFrame(targets, columns=cols).to_csv(os.path.join(self.output_dir, 'targets.csv'), index=False)
        except Exception:
            pass
        
        # 计算各项指标
        metrics = {}
        
        # 每个输出维度的指标
        for i in range(7):
            mae = mean_absolute_error(targets[:, i], predictions[:, i])
            rmse = np.sqrt(mean_squared_error(targets[:, i], predictions[:, i]))
            r2 = r2_score(targets[:, i], predictions[:, i])
            
            metrics[f'dim_{i+1}'] = {
                'mae': mae,
                'rmse': rmse,
                'r2': r2
            }
        
        # 整体指标
        metrics['overall'] = {
            'mae': mean_absolute_error(targets, predictions),
            'rmse': np.sqrt(mean_squared_error(targets, predictions)),
            'r2': r2_score(targets, predictions)
        }
        
        # 保存 metrics 文件
        try:
            import json
            with open(os.path.join(self.output_dir, 'metrics.json'), 'w', encoding='utf-8') as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

        # 生成并保存误差分析图到输出目录
        try:
            self.analyze_prediction_errors(predictions, targets)
            # 图像保存将在内部直接写入 output_dir
        except Exception:
            pass

        return metrics, predictions, targets

    def fit_temperature(self, model, val_loader, model_type, output_dir):
        """在验证集上学习温度缩放参数并保存到 models/ 和 output_dir"""
        import torch as _torch
        model.eval()
        logits_list = []
        targets_list = []
        with _torch.no_grad():
            for batch in val_loader:
                sequences = batch['sequence'].to(self.device)
                word_features = batch['word_features'].to(self.device)
                temporal_features = batch['temporal_features'].to(self.device)
                targets = batch['target'].to(self.device)
                logits, _ = model(sequences, word_features, temporal_features)
                logits_list.append(logits.cpu())
                targets_list.append(targets.cpu())

        if not logits_list:
            return 1.0

        logits = _torch.cat(logits_list, dim=0)
        targets = _torch.cat(targets_list, dim=0)

        # 可学习的温度参数（正数），对数域优化更稳定
        temperature = _torch.ones(1, requires_grad=True, device=self.device)
        optimizer = _torch.optim.LBFGS([temperature], lr=0.1, max_iter=50)
        nll_criterion = _torch.nn.KLDivLoss(reduction='batchmean')

        def _eval():
            optimizer.zero_grad()
            scaled = _torch.log_softmax(logits / temperature, dim=-1)
            target_probs = _torch.softmax(targets, dim=-1)
            loss = nll_criterion(scaled, target_probs)
            loss.backward()
            return loss

        try:
            optimizer.step(_eval)
            T = float(temperature.detach().cpu().item())
        except Exception:
            T = 1.0

        # 保存温度到 files
        try:
            os.makedirs(output_dir, exist_ok=True)
            # 保存到 models 以便 predict.py 使用
            import torch as _torch
            _torch.save(_torch.tensor(T), os.path.join('models', f'temperature_{model_type}.pt'))
            # 文本备份
            with open(os.path.join(output_dir, 'temperature.txt'), 'w', encoding='utf-8') as f:
                f.write(str(T))
        except Exception:
            pass

        return T
    
    def compare_models(self):
        """比较LSTM和Transformer模型的性能"""
        lstm_metrics, lstm_pred, lstm_target = self.evaluate_model('lstm')
        transformer_metrics, trans_pred, trans_target = self.evaluate_model('transformer')
        
        comparison = {
            'LSTM': lstm_metrics,
            'Transformer': transformer_metrics
        }
        
        # 绘制比较图
        self.plot_model_comparison(comparison)
        
        return comparison
    
    def plot_model_comparison(self, comparison):
        """绘制模型比较图"""
        models = list(comparison.keys())
        metrics = ['mae', 'rmse', 'r2']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, metric in enumerate(metrics):
            values = [comparison[model]['overall'][metric] for model in models]
            
            bars = axes[i].bar(models, values, color=['#1f77b4', '#ff7f0e'], alpha=0.7)
            axes[i].set_title(f'Overall {metric.upper()}')
            axes[i].set_ylabel(metric.upper())
            
            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.001,
                           f'{value:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        outp = os.path.join(self.output_dir, 'model_comparison.png')
        plt.savefig(outp, dpi=300, bbox_inches='tight')
        plt.close()
    
    def analyze_prediction_errors(self, predictions, targets):
        """分析预测误差"""
        errors = predictions - targets
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        feature_names = ['1 try', '2 tries', '3 tries', '4 tries', 
                        '5 tries', '6 tries', 'X', 'Overall']
        
        for i in range(7):
            ax = axes[i]
            ax.hist(errors[:, i], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
            ax.set_title(f'Error Distribution - {feature_names[i]}')
            ax.set_xlabel('Prediction Error')
            ax.set_ylabel('Frequency')
            ax.axvline(x=0, color='red', linestyle='--', alpha=0.8)
            
            # 添加统计信息
            mean_error = np.mean(errors[:, i])
            std_error = np.std(errors[:, i])
            ax.text(0.05, 0.95, f'Mean: {mean_error:.4f}\nStd: {std_error:.4f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 总体误差分布
        overall_errors = errors.flatten()
        axes[7].hist(overall_errors, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[7].set_title('Overall Error Distribution')
        axes[7].set_xlabel('Prediction Error')
        axes[7].set_ylabel('Frequency')
        axes[7].axvline(x=0, color='red', linestyle='--', alpha=0.8)
        
        mean_overall = np.mean(overall_errors)
        std_overall = np.std(overall_errors)
        axes[7].text(0.05, 0.95, f'Mean: {mean_overall:.4f}\nStd: {std_overall:.4f}', 
                    transform=axes[7].transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        outp = os.path.join(self.output_dir, 'prediction_errors_analysis.png')
        plt.savefig(outp, dpi=300, bbox_inches='tight')
        plt.close()

def main():
    evaluator = ModelEvaluator()
    
    print("开始模型评估...")
    
    # 比较两个模型
    comparison = evaluator.compare_models()
    
    print("\n模型性能比较:")
    print("=" * 50)
    for model_name, metrics in comparison.items():
        print(f"\n{model_name}:")
        overall = metrics['overall']
        print(f"  整体 MAE: {overall['mae']:.4f}")
        print(f"  整体 RMSE: {overall['rmse']:.4f}")
        print(f"  整体 R²: {overall['r2']:.4f}")
    
    # 详细分析LSTM模型的预测误差
    lstm_metrics, lstm_pred, lstm_target = evaluator.evaluate_model('lstm')
    if lstm_metrics is not None:
        evaluator.analyze_prediction_errors(lstm_pred, lstm_target)

if __name__ == "__main__":
    main()