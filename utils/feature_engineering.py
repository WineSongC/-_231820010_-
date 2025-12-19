import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import re

class WordleFeatureEngineer:
    def __init__(self):
        self.common_letters = ['e', 'a', 'r', 'i', 'o', 't', 'n', 's', 'l', 'c']
        self.vowels = ['a', 'e', 'i', 'o', 'u']
        
    def extract_word_features(self, word):
        """提取单词级别的特征"""
        word = str(word).lower()
        
        features = {
            'word_length': len(word),
            'vowel_count': sum(1 for char in word if char in self.vowels),
            'consonant_count': sum(1 for char in word if char not in self.vowels),
            'unique_letters': len(set(word)),
            'common_letters_score': sum(1 for char in word if char in self.common_letters),
            'has_double_letters': int(any(word[i] == word[i+1] for i in range(len(word)-1))),
            'starts_with_vowel': int(word[0] in self.vowels) if word else 0,
            'ends_with_vowel': int(word[-1] in self.vowels) if word else 0
        }
        
        # 计算难度分数（基于字母频率和重复）
        letter_freq_score = sum(self.common_letters.index(char) + 1 for char in word if char in self.common_letters)
        uniqueness_penalty = 5 - features['unique_letters']  # 重复字母可能更容易
        features['difficulty_score'] = letter_freq_score + uniqueness_penalty
        
        return features
    
    def extract_temporal_features(self, date_series):
        """提取时间特征"""
        temporal_features = pd.DataFrame({
            'day_of_week': date_series.dt.dayofweek,
            'month': date_series.dt.month,
            'is_weekend': (date_series.dt.dayofweek >= 5).astype(int),
            'day_of_year': date_series.dt.dayofyear,
            'week_of_year': date_series.dt.isocalendar().week
        })
        return temporal_features

    def _find_column(self, df, candidates, required=True):
        """在 DataFrame 中查找第一个匹配的列名列表，返回列名或 None/抛错。"""
        for c in candidates:
            if c in df.columns:
                return c
        if required:
            raise ValueError(f"Required column not found. Tried: {candidates}. Available columns: {list(df.columns)}")
        return None
    
    def calculate_game_metrics(self, df):
        """计算游戏表现指标"""
        # 计算平均尝试次数（尝试智能匹配列名）
        attempt_cols = []
        for i in range(1, 7):
            found = None
            for col in df.columns:
                low = col.lower()
                if str(i) in low and ('try' in low or 'tries' in low):
                    found = col
                    break
            if found is None:
                raise ValueError(f"Could not find column for '{i} try(s)'. Available columns: {list(df.columns)}")
            attempt_cols.append(found)

        # 如果存在第7类（7 or more），尝试匹配
        seventh_col = None
        for col in df.columns:
            low = col.lower()
            if ('7' in low and ('more' in low or '7 or' in low or 'x' in low)) or '7 or' in low:
                seventh_col = col
                break

        weights = [1, 2, 3, 4, 5, 6]
        attempts_df = df[attempt_cols].fillna(0)
        df['success_rate'] = attempts_df.sum(axis=1)

        # avg_attempts：按百分比存储（若非百分比，结果仍尽量合理）
        df['avg_attempts'] = (attempts_df.values * np.array(weights)).sum(axis=1) / 100.0
        if seventh_col is not None:
            df['avg_attempts'] += (df[seventh_col].fillna(0) * 7) / 100.0

        # 困难模式比例：尝试多个候选列名
        hard_mode_col = self._find_column(df, ['Number in hard mode', 'number_in_hard_mode', 'Hard mode', 'hard_mode'], required=False)
        num_results_col = self._find_column(df, ['Number of reported results', 'number_of_reported_results', 'reported_results', 'Number reported'], required=False)
        if hard_mode_col is not None and num_results_col is not None:
            df['hard_mode_ratio'] = df[hard_mode_col] / df[num_results_col]
        else:
            df['hard_mode_ratio'] = 0.0

        # 玩家参与度变化
        if num_results_col is not None:
            df['results_change'] = df[num_results_col].pct_change()
        else:
            df['results_change'] = 0.0

        return df
    
    def create_rolling_features(self, df, window=7):
        """创建滚动统计特征"""
        df = df.sort_values('Date')
        
        # 滚动平均
        for col in ['success_rate', 'avg_attempts', 'hard_mode_ratio']:
            df[f'rolling_avg_{col}'] = df[col].rolling(window=window, min_periods=1).mean()
            df[f'rolling_std_{col}'] = df[col].rolling(window=window, min_periods=1).std()
        
        return df
    
    def extract_features(self, df):
        """主特征提取函数"""
        # 单词特征：容错查找列名
        word_col = self._find_column(df, ['Word', 'word', 'Answer', 'answer', 'target_word', 'wordle_word'])
        word_features = df[word_col].apply(self.extract_word_features).apply(pd.Series)
        df = pd.concat([df, word_features], axis=1)
        
        # 时间特征
        temporal_features = self.extract_temporal_features(df['Date'])
        df = pd.concat([df, temporal_features], axis=1)
        
        # 游戏指标（尝试列名可能不同，calculate_game_metrics 内部会检查）
        df = self.calculate_game_metrics(df)
        
        # 滚动特征
        df = self.create_rolling_features(df)
        
        # 处理缺失值
        df = df.fillna(method='ffill').fillna(method='bfill')
        
        return df