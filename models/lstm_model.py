import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

class WordleLSTMPredictor(nn.Module):
    def __init__(self, config_path='config/config.yaml'):
        super(WordleLSTMPredictor, self).__init__()
        
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        model_config = self.config['model']['lstm']
        
        # 序列特征维度
        self.sequence_dim = 10  # 根据特征工程调整
        # 与 data_loader 中选取的单词特征列数保持一致（6个特征）
        self.word_feature_dim = 6
        self.temporal_feature_dim = 3
        self.output_dim = 7  # 预测7个类别的分布
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=self.sequence_dim,
            hidden_size=model_config['hidden_dim'],
            num_layers=model_config['num_layers'],
            batch_first=True,
            dropout=model_config['dropout'] if model_config['num_layers'] > 1 else 0,
            bidirectional=True
        )
        
        # 注意力机制
        self.attention = nn.MultiheadAttention(
            embed_dim=model_config['hidden_dim'] * 2,
            num_heads=8,
            dropout=model_config['dropout'],
            batch_first=True
        )
        
        # 特征融合层
        self.word_feature_encoder = nn.Sequential(
            nn.Linear(self.word_feature_dim, 64),
            nn.ReLU(),
            nn.Dropout(model_config['dropout']),
            nn.Linear(64, 32)
        )
        
        self.temporal_feature_encoder = nn.Sequential(
            nn.Linear(self.temporal_feature_dim, 16),
            nn.ReLU(),
            nn.Dropout(model_config['dropout']),
            nn.Linear(16, 8)
        )
        
        # 全连接层
        combined_dim = model_config['hidden_dim'] * 2 + 32 + 8
        
        self.fc_layers = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(model_config['dropout']),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(model_config['dropout']),
            nn.Linear(128, self.output_dim)
        )
        
    def forward(self, sequence, word_features, temporal_features):
        # LSTM处理序列
        lstm_out, (hidden, cell) = self.lstm(sequence)
        
        # 注意力机制
        attended_out, attention_weights = self.attention(
            lstm_out, lstm_out, lstm_out
        )
        
        # 取最后一个时间步
        lstm_features = attended_out[:, -1, :]
        
        # 编码其他特征
        word_encoded = self.word_feature_encoder(word_features)
        temporal_encoded = self.temporal_feature_encoder(temporal_features)
        
        # 特征融合
        combined_features = torch.cat([lstm_features, word_encoded, temporal_encoded], dim=1)
        
        # 输出预测
        output = self.fc_layers(combined_features)
        
        return output, attention_weights

class WordleLoss(nn.Module):
    def __init__(self):
        super(WordleLoss, self).__init__()
        self.kl_divergence = nn.KLDivLoss(reduction='batchmean')
        self.mse_loss = nn.MSELoss()
        
    def forward(self, predictions, targets):
        # KL散度用于概率分布匹配
        kl_loss = self.kl_divergence(
            F.log_softmax(predictions, dim=-1),
            F.softmax(targets, dim=-1)
        )
        
        # MSE用于数值稳定性
        mse_loss = self.mse_loss(predictions, targets)
        
        # 组合损失
        total_loss = kl_loss + 0.1 * mse_loss
        
        return total_loss