import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
import yaml
import os

class WordleDataset(Dataset):
    def __init__(self, sequences, targets, word_features, temporal_features):
        self.sequences = sequences
        self.targets = targets
        self.word_features = word_features
        self.temporal_features = temporal_features
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        sequence = torch.FloatTensor(self.sequences[idx])
        target = torch.FloatTensor(self.targets[idx])
        word_feat = torch.FloatTensor(self.word_features[idx])
        temporal_feat = torch.FloatTensor(self.temporal_features[idx])
        
        return {
            'sequence': sequence,
            'word_features': word_feat,
            'temporal_features': temporal_feat,
            'target': target
        }

class WordleDataLoader:
    def __init__(self, config_path='config/config.yaml'):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        self.sequence_length = self.config['data']['sequence_length']
        self.scalers = {}
        
    def load_raw_data(self):
        """加载原始Wordle数据"""
        path = self.config['data']['raw_data_path']
        # 支持 Excel 或 CSV 自动识别，并尝试不同的 header 行以应对合并或错位的表头
        def read_with_header(h):
            if str(path).lower().endswith('.csv'):
                return pd.read_csv(path, header=h)
            else:
                return pd.read_excel(path, header=h)

        # 先尝试默认 header=0
        try:
            df0 = read_with_header(0)
        except Exception:
            df0 = None

        # 再尝试 header=1（很多 Excel 导出文件会有额外的前置行）
        try:
            df1 = read_with_header(1)
        except Exception:
            df1 = None

        # 选择包含更多非-Unnamed 列或包含 Date/Word 的版本
        def score_df(d):
            if d is None:
                return -1
            cols = list(d.columns)
            unnamed_count = sum(1 for c in cols if str(c).startswith('Unnamed'))
            # 想要尽量少的 Unnamed
            score = -unnamed_count
            # 如果包含常用列则加分
            for want in ['Date', 'Word', 'word', 'Answer']:
                if want in cols:
                    score += 10
            return score

        candidates = [df0, df1]
        best = max(candidates, key=score_df)
        if best is None:
            raise FileNotFoundError(f"Unable to read data file: {path}")
        df = best

        # 尝试多种常见的日期列名，如果没有则尝试自动识别
        date_candidates = ['Date', 'date', '日期', 'date_time', 'timestamp', 'time']
        found_date_col = None
        for col in date_candidates:
            if col in df.columns:
                found_date_col = col
                break

        if found_date_col is None:
            # 按列尝试解析为日期，如果超过一半的行可解析，则认为找到日期列
            for col in df.columns:
                try:
                    parsed = pd.to_datetime(df[col], errors='coerce')
                    if parsed.notna().sum() >= max(1, int(0.5 * len(df))):
                        found_date_col = col
                        break
                except Exception:
                    continue

        if found_date_col is not None:
            df['Date'] = pd.to_datetime(df[found_date_col], errors='coerce')
            df = df.sort_values('Date').reset_index(drop=True)
        else:
            print('Warning: 未找到可解析的日期列，数据将按原顺序使用。')

        return df
    
    def create_sequences(self, data, feature_columns, target_columns):
        """创建时间序列数据"""
        sequences = []
        targets = []
        word_features = []
        temporal_features = []
        
        for i in range(len(data) - self.sequence_length):
            seq = data[feature_columns].iloc[i:i+self.sequence_length].values
            target = data[target_columns].iloc[i+self.sequence_length].values
            
            # 单词特征（使用目标单词的特征）
            word_feat = data[['word_length', 'vowel_count', 'consonant_count', 
                            'unique_letters', 'common_letters_score', 
                            'difficulty_score']].iloc[i+self.sequence_length].values
            
            # 时间特征
            temp_feat = data[['day_of_week', 'month', 'is_weekend']].iloc[i+self.sequence_length].values
            
            sequences.append(seq)
            targets.append(target)
            word_features.append(word_feat)
            temporal_features.append(temp_feat)
            
        return np.array(sequences), np.array(targets), np.array(word_features), np.array(temporal_features)
    
    def prepare_data(self, model_type='lstm', force_reprocess=False):
        """准备训练数据"""
        from utils.feature_engineering import WordleFeatureEngineer
        
        # 加载和特征工程
        df = self.load_raw_data()
        engineer = WordleFeatureEngineer()

        processed_path = self.config['data'].get('processed_data_path', 'data/processed/wordle_processed.csv')
        # 如果已有处理好的文件且不强制重处理，则直接读取
        if (not force_reprocess) and os.path.exists(processed_path):
            try:
                df_processed = pd.read_csv(processed_path)
                # 尝试把 Date 列解析回 datetime（若存在）
                if 'Date' in df_processed.columns:
                    df_processed['Date'] = pd.to_datetime(df_processed['Date'], errors='coerce')
            except Exception:
                # 若读取失败，则重新计算
                df_processed = engineer.extract_features(df)
        else:
            df_processed = engineer.extract_features(df)
            # 保存处理后的数据以便复用
            os.makedirs(os.path.dirname(processed_path), exist_ok=True)
            try:
                df_processed.to_csv(processed_path, index=False)
            except Exception:
                pass
        
        # 定义特征和目标
        feature_columns = ['1 try', '2 tries', '3 tries', '4 tries', '5 tries', 
                          '6 tries', '7 or more tries (X)', 'hard_mode_ratio',
                          'success_rate', 'avg_attempts']
        
        target_columns = ['1 try', '2 tries', '3 tries', '4 tries', '5 tries', 
                         '6 tries', '7 or more tries (X)']
        
        # 创建序列
        sequences, targets, word_features, temporal_features = self.create_sequences(
            df_processed, feature_columns, target_columns
        )

        # 将生成的特征数组保存到 data/features/ 目录，便于离线分析与复用
        features_dir = os.path.join('data', 'features')
        os.makedirs(features_dir, exist_ok=True)
        try:
            np.save(os.path.join(features_dir, 'sequences.npy'), sequences)
            np.save(os.path.join(features_dir, 'targets.npy'), targets)
            np.save(os.path.join(features_dir, 'word_features.npy'), word_features)
            np.save(os.path.join(features_dir, 'temporal_features.npy'), temporal_features)
            # 保存小样本 csv 便于快速查看
            sample_df = pd.DataFrame(sequences.reshape(sequences.shape[0], -1))
            sample_df['target_0'] = np.arange(len(sequences))
            sample_df.head(20).to_csv(os.path.join(features_dir, 'sequences_sample.csv'), index=False)
        except Exception:
            pass
        
        # 数据集划分
        train_size = int(len(sequences) * (1 - self.config['data']['test_size'] - self.config['data']['validation_size']))
        val_size = int(len(sequences) * self.config['data']['validation_size'])

        # 对数值特征进行标准化：仅基于训练集计算 scaler，避免信息泄露
        if len(sequences) > 0:
            seq_shape = sequences.shape  # (N, seq_len, feat_dim)
            feat_dim = seq_shape[2]
            seq_train_flat = sequences[:train_size].reshape(-1, feat_dim)
            seq_scaler = StandardScaler().fit(seq_train_flat)
            sequences = seq_scaler.transform(sequences.reshape(-1, feat_dim)).reshape(seq_shape)
            self.scalers['sequence'] = seq_scaler

            # word_features 标准化
            wf_shape = word_features.shape  # (N, wf_dim)
            if wf_shape[0] > 0:
                wf_scaler = StandardScaler().fit(word_features[:train_size])
                word_features = wf_scaler.transform(word_features)
                self.scalers['word_features'] = wf_scaler

            # temporal_features 标准化
            tf_shape = temporal_features.shape
            if tf_shape[0] > 0:
                tf_scaler = StandardScaler().fit(temporal_features[:train_size])
                temporal_features = tf_scaler.transform(temporal_features)
                self.scalers['temporal_features'] = tf_scaler

        # 序列化并保存 scalers 以便 predict/部署时复用
        try:
            scalers_path = os.path.join(features_dir, 'scalers.pkl')
            with open(scalers_path, 'wb') as f:
                pickle.dump(self.scalers, f)
        except Exception:
            pass
        
        train_data = WordleDataset(
            sequences[:train_size], targets[:train_size],
            word_features[:train_size], temporal_features[:train_size]
        )
        
        val_data = WordleDataset(
            sequences[train_size:train_size+val_size], targets[train_size:train_size+val_size],
            word_features[train_size:train_size+val_size], temporal_features[train_size:train_size+val_size]
        )
        
        test_data = WordleDataset(
            sequences[train_size+val_size:], targets[train_size+val_size:],
            word_features[train_size+val_size:], temporal_features[train_size+val_size:]
        )
        
        # 创建数据加载器，使用 model_type 指定的 batch_size（回退到 lstm）
        batch_cfg = self.config['model'].get(model_type, self.config['model'].get('lstm', {}))
        batch_size = batch_cfg.get('batch_size', 32)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader, df_processed