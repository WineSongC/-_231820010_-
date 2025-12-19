import torch
import pandas as pd
import numpy as np
import yaml
from datetime import datetime, timedelta
import argparse
import warnings
import os
import re
warnings.filterwarnings('ignore')

from utils.data_loader import WordleDataLoader
from models.lstm_model import WordleLSTMPredictor
from models.transformer_model import WordleTransformerPredictor
from utils.feature_engineering import WordleFeatureEngineer

class WordlePredictor:
    def __init__(self, model_type='lstm', config_path='config/config.yaml', viz_dir=None):
        self.config_path = config_path
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.model_type = model_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 加载模型
        if model_type == 'lstm':
            self.model = WordleLSTMPredictor(config_path).to(self.device)
            model_path = 'models/best_lstm_model.pth'
        else:
            self.model = WordleTransformerPredictor(config_path).to(self.device)
            model_path = 'models/best_transformer_model.pth'
        
        # 加载训练好的权重
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            print(f"成功加载 {model_type.upper()} 模型")
        except FileNotFoundError:
            print(f"警告: 未找到训练好的模型 {model_path}，请先运行 train.py")
            return
        
        self.model.eval()
        
        # 初始化特征工程和数据加载器并尽量复用训练时的处理（包含 scalers）
        self.feature_engineer = WordleFeatureEngineer()
        self.data_loader = WordleDataLoader(config_path)

        # 尝试从磁盘加载已保存的 scalers（如果存在），优先保证与训练一致的预处理
        try:
            import pickle
            scalers_path = os.path.join('data', 'features', 'scalers.pkl')
            if os.path.exists(scalers_path):
                with open(scalers_path, 'rb') as f:
                    self.data_loader.scalers = pickle.load(f)
        except Exception:
            pass

        # 使用 prepare_data 来加载或生成处理后的数据（不会强制重处理）
        try:
            _, _, _, df_processed = self.data_loader.prepare_data()
            self.processed_data = df_processed
        except Exception:
            # 回退：直接从原始数据做特征工程
            self.historical_data = self.data_loader.load_raw_data()
            self.processed_data = self.feature_engineer.extract_features(self.historical_data)

        # 尝试加载 temperature 缩放参数（若存在）以在预测时校准概率
        self.temperature = 1.0
        try:
            import torch as _torch
            temp_path = os.path.join('models', f'temperature_{self.model_type}.pt')
            if os.path.exists(temp_path):
                self.temperature = float(_torch.load(temp_path).item())
                print(f"Loaded temperature scaling: {self.temperature:.4f}")
        except Exception:
            self.temperature = 1.0
        
        # 可视化工具（可指定保存目录）
        self.viz_dir = viz_dir
        self.visualizer = PredictionVisualizer(output_dir=viz_dir)
    
    def prepare_prediction_input(self, target_word, target_date):
        """准备预测输入数据"""
        # 确保目标日期是datetime对象
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date)
        
        # 获取最近的历史数据作为序列
        sequence_length = int(self.config['data']['sequence_length'])
        recent_data = self.processed_data.tail(sequence_length).copy()
        
        if len(recent_data) < sequence_length:
            raise ValueError(f"历史数据不足，需要至少 {sequence_length} 天的数据")
        
        # 提取序列特征
        feature_columns = ['1 try', '2 tries', '3 tries', '4 tries', '5 tries', 
                          '6 tries', '7 or more tries (X)', 'hard_mode_ratio',
                          'success_rate', 'avg_attempts']
        
        sequence = recent_data[feature_columns].values
        
        # 创建目标单词的特征
        word_features_dict = self.feature_engineer.extract_word_features(target_word)
        word_features = np.array([word_features_dict[col] for col in [
            'word_length', 'vowel_count', 'consonant_count', 'unique_letters', 
            'common_letters_score', 'difficulty_score'
        ]])
        
        # 创建时间特征
        temporal_features_dict = {
            'day_of_week': target_date.weekday(),
            'month': target_date.month,
            'is_weekend': 1 if target_date.weekday() >= 5 else 0
        }
        temporal_features = np.array([
            temporal_features_dict['day_of_week'],
            temporal_features_dict['month'],
            temporal_features_dict['is_weekend']
        ])
        # 使用训练时的 scaler 对输入进行标准化（若存在）以保证一致性
        try:
            seq_scaler = self.data_loader.scalers.get('sequence', None)
            if seq_scaler is not None:
                sshape = sequence.shape  # (seq_len, feat_dim)
                sequence = seq_scaler.transform(sequence.reshape(-1, sshape[1])).reshape(sshape)

            wf_scaler = self.data_loader.scalers.get('word_features', None)
            if wf_scaler is not None:
                word_features = wf_scaler.transform(word_features.reshape(1, -1))[0]

            tf_scaler = self.data_loader.scalers.get('temporal_features', None)
            if tf_scaler is not None:
                temporal_features = tf_scaler.transform(temporal_features.reshape(1, -1))[0]
        except Exception:
            # 若 scaler 不可用或转换失败，继续使用原始特征并给出提示
            warnings.warn('未能使用训练集 scaler 标准化输入，继续使用原始特征。')

        return sequence, word_features, temporal_features, word_features_dict
    
    def predict_single(self, target_word, target_date):
        """对单个单词进行预测"""
        try:
            sequence, word_features, temporal_features, word_features_dict = self.prepare_prediction_input(
                target_word, target_date
            )
            
            # 转换为tensor
            sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
            word_features_tensor = torch.FloatTensor(word_features).unsqueeze(0).to(self.device)
            temporal_features_tensor = torch.FloatTensor(temporal_features).unsqueeze(0).to(self.device)
            
            # 进行预测（模型返回 logits -> 转为概率）
            with torch.no_grad():
                logits, attention_weights = self.model(
                    sequence_tensor, word_features_tensor, temporal_features_tensor
                )

            # 应用温度缩放以校准概率
            T = float(getattr(self, 'temperature', 1.0) or 1.0)
            probs = torch.softmax(logits / T, dim=-1).cpu().numpy()[0] * 100.0
            return probs, attention_weights, word_features_dict
            
        except Exception as e:
            print(f"预测过程中出现错误: {e}")
            return None, None, None
    
    def predict_multiple(self, word_date_pairs):
        """预测多个单词-日期组合"""
        results = []
        
        for word, date in word_date_pairs:
            prediction, _, word_features = self.predict_single(word, date)
            
            if prediction is not None:
                result = {
                    'word': word,
                    'date': date,
                    'predictions': {
                        '1_try': round(prediction[0], 1),
                        '2_tries': round(prediction[1], 1),
                        '3_tries': round(prediction[2], 1),
                        '4_tries': round(prediction[3], 1),
                        '5_tries': round(prediction[4], 1),
                        '6_tries': round(prediction[5], 1),
                        'failed': round(prediction[6], 1)
                    },
                    'word_features': word_features,
                    'success_rate': round(100 - prediction[6], 1),
                    'avg_attempts': round(
                        sum((i+1) * prediction[i] for i in range(6)) / 100 + 7 * prediction[6] / 100, 2
                    )
                }
                results.append(result)
        
        return results
    
    def analyze_word_difficulty(self, word):
        """分析单词难度"""
        word_features = self.feature_engineer.extract_word_features(word)
        
        # 基于特征计算难度等级
        difficulty_score = word_features['difficulty_score']
        unique_letters = word_features['unique_letters']
        common_letters = word_features['common_letters_score']
        
        if difficulty_score < 15:
            difficulty_level = "简单"
        elif difficulty_score < 25:
            difficulty_level = "中等"
        else:
            difficulty_level = "困难"
        
        analysis = {
            'word': word,
            'difficulty_level': difficulty_level,
            'difficulty_score': difficulty_score,
            'unique_letters': unique_letters,
            'common_letters': common_letters,
            'features': word_features
        }
        
        return analysis

class PredictionVisualizer:
    def __init__(self, output_dir=None):
        self.colors = ['#2E8B57', '#3CB371', '#90EE90', '#F0E68C', '#FFA07A', '#FF6347', '#DC143C']
        self.labels = ['1次尝试', '2次尝试', '3次尝试', '4次尝试', '5次尝试', '6次尝试', '失败']
        # 输出目录（若为 None 则使用当前工作目录）
        self.output_dir = output_dir or os.getcwd()
        os.makedirs(self.output_dir, exist_ok=True)
    
    def plot_prediction_distribution(self, predictions, word, date):
        """绘制预测分布图"""
        import matplotlib.pyplot as plt
        import matplotlib.font_manager as fm
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # 饼图
        wedges, texts, autotexts = ax1.pie(
            predictions, labels=self.labels, colors=self.colors, autopct='%1.1f%%',
            startangle=90
        )
        ax1.set_title(f'{word} - {date}\n预测完成分布', fontsize=14, fontweight='bold')
        
        # 美化饼图文本
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        # 柱状图
        bars = ax2.bar(range(7), predictions, color=self.colors, alpha=0.8)
        ax2.set_xlabel('尝试次数')
        ax2.set_ylabel('百分比 (%)')
        ax2.set_title('完成分布柱状图')
        ax2.set_xticks(range(7))
        ax2.set_xticklabels(self.labels, rotation=45)
        
        # 在柱子上添加数值
        for bar, value in zip(bars, predictions):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{value:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        # 清洗文件名
        safe_word = re.sub(r'[^A-Za-z0-9_-]', '_', str(word))
        safe_date = re.sub(r'[^A-Za-z0-9_-]', '_', str(date))
        out_path = os.path.join(self.output_dir, f'prediction_{safe_word}_{safe_date}.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_comparison(self, predictions_list):
        """比较多个预测结果"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        metrics = ['成功率', '平均尝试次数', '一次猜中率', '失败率']
        
        for i, metric in enumerate(metrics):
            values = []
            labels = []
            
            for pred in predictions_list:
                if metric == '成功率':
                    values.append(pred['success_rate'])
                elif metric == '平均尝试次数':
                    values.append(pred['avg_attempts'])
                elif metric == '一次猜中率':
                    values.append(pred['predictions']['1_try'])
                elif metric == '失败率':
                    values.append(pred['predictions']['failed'])
                
                labels.append(f"{pred['word']}\n({pred['date']})")
            
            bars = axes[i].bar(labels, values, color=self.colors[i], alpha=0.7)
            axes[i].set_title(metric)
            axes[i].tick_params(axis='x', rotation=45)
            
            # 添加数值标签
            for bar, value in zip(bars, values):
                height = bar.get_height()
                axes[i].text(bar.get_x() + bar.get_width()/2., height + 0.1,
                           f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        out_path = os.path.join(self.output_dir, 'prediction_comparison.png')
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_prediction_report(self, prediction_result, word_analysis):
        """创建预测报告"""
        print("=" * 60)
        print("WORDLE 预测报告")
        print("=" * 60)
        print(f"单词: {prediction_result['word']}")
        print(f"日期: {prediction_result['date']}")
        print(f"难度等级: {word_analysis['difficulty_level']}")
        print(f"难度分数: {word_analysis['difficulty_score']:.1f}")
        print("\n预测分布:")
        print("-" * 30)
        keys = ['1_try', '2_tries', '3_tries', '4_tries', '5_tries', '6_tries', 'failed']
        for i, label in enumerate(self.labels):
            k = keys[i]
            print(f"{label}: {prediction_result['predictions'].get(k, 0)}%")
        
        print("\n关键指标:")
        print("-" * 30)
        print(f"成功率: {prediction_result['success_rate']}%")
        print(f"平均尝试次数: {prediction_result['avg_attempts']}")
        print(f"一次猜中概率: {prediction_result['predictions']['1_try']}%")
        print(f"失败率: {prediction_result['predictions']['failed']}%")
        
        print("\n单词特征:")
        print("-" * 30)
        features = word_analysis['features']
        print(f"单词长度: {features['word_length']}")
        print(f"元音数量: {features['vowel_count']}")
        print(f"辅音数量: {features['consonant_count']}")
        print(f"独特字母: {features['unique_letters']}")
        print(f"常见字母分数: {features['common_letters_score']}")
        print("=" * 60)

def main():
    parser = argparse.ArgumentParser(description='Wordle 玩家表现预测')
    parser.add_argument('--word', type=str, required=True, help='要预测的单词')
    parser.add_argument('--date', type=str, required=True, help='预测日期 (YYYY-MM-DD)')
    parser.add_argument('--model', type=str, choices=['lstm', 'transformer'], 
                       default='lstm', help='选择模型类型')
    parser.add_argument('--compare', action='store_true', help='比较多个单词')
    parser.add_argument('--input-file', type=str, help='从文件读取要预测的单词（每行一个单词，可选日期，格式: WORD,YYYY-MM-DD）')
    parser.add_argument('--output', type=str, help='预测结果输出路径（CSV 或 JSON，根据扩展名决定）')
    parser.add_argument('--viz-dir', type=str, help='保存可视化结果的目录（默认当前目录）')
    
    args = parser.parse_args()
    
    # 初始化预测器
    predictor = WordlePredictor(model_type=args.model, viz_dir=args.viz_dir)
    
    # 若传入 input file，则优先读取文件中的词进行批量预测，文件可为每行 "WORD,YYYY-MM-DD" 或仅单词
    if args.input_file:
        pairs = []
        with open(args.input_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) == 1:
                    w = parts[0]
                    d = pd.to_datetime('today').strftime('%Y-%m-%d')
                else:
                    w, d = parts[0], parts[1]
                pairs.append((w, d))

        results = predictor.predict_multiple(pairs)

        # 保存输出
        if args.output:
            out = args.output
            df_out = pd.DataFrame([{
                'word': r['word'], 'date': r['date'],
                'success_rate': r['success_rate'], 'avg_attempts': r['avg_attempts'],
                **{k: v for k, v in r['predictions'].items()}
            } for r in results])
            if out.lower().endswith('.csv'):
                df_out.to_csv(out, index=False)
            else:
                df_out.to_json(out, orient='records', force_ascii=False)

        # 直接 print 简短报告
        for r in results:
            predictor.visualizer.create_prediction_report(r, predictor.analyze_word_difficulty(r['word']))
        return

    if args.compare:
        # 比较多个单词的预测
        test_words = [
            ('EERIE', '2023-03-01'),
            ('APPLE', '2023-03-01'),
            ('ZYGOTE', '2023-03-01'),
            ('CRANE', '2023-03-01')
        ]

        results = predictor.predict_multiple(test_words)

        # 分析每个单词的难度
        analyses = [predictor.analyze_word_difficulty(word) for word, _ in test_words]

        # 显示结果
        for i, (result, analysis) in enumerate(zip(results, analyses)):
            print(f"\n{i+1}. {result['word']} 预测结果:")
            predictor.visualizer.create_prediction_report(result, analysis)

        # 绘制比较图
        predictor.visualizer.plot_comparison(results)

    else:
        # 单个单词预测
        prediction_result = predictor.predict_single(args.word, args.date)
        
        if prediction_result[0] is not None:
            predictions, _, _ = prediction_result
            
            # 分析单词难度
            word_analysis = predictor.analyze_word_difficulty(args.word)
            
            # 构建结果字典
            result_dict = {
                'word': args.word,
                'date': args.date,
                'predictions': {
                    '1_try': round(predictions[0], 1),
                    '2_tries': round(predictions[1], 1),
                    '3_tries': round(predictions[2], 1),
                    '4_tries': round(predictions[3], 1),
                    '5_tries': round(predictions[4], 1),
                    '6_tries': round(predictions[5], 1),
                    'failed': round(predictions[6], 1)
                },
                'success_rate': round(100 - predictions[6], 1),
                'avg_attempts': round(
                    sum((i+1) * predictions[i] for i in range(6)) / 100 + 7 * predictions[6] / 100, 2
                )
            }
            
            # 显示报告
            predictor.visualizer.create_prediction_report(result_dict, word_analysis)
            
            # 绘制分布图
            predictor.visualizer.plot_prediction_distribution(predictions, args.word, args.date)
        else:
            print("预测失败，请检查输入数据。")

if __name__ == "__main__":
    main()