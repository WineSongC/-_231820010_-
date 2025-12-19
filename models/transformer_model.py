import torch
import torch.nn as nn
import yaml

class WordleTransformerPredictor(nn.Module):
    def __init__(self, config_path='config/config.yaml'):
        super(WordleTransformerPredictor, self).__init__()
        
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        model_config = self.config['model']['transformer']
        
        self.sequence_dim = 10
        self.word_feature_dim = 8
        self.temporal_feature_dim = 3
        self.output_dim = 7
        
        # 位置编码
        self.pos_encoder = PositionalEncoding(
            d_model=model_config['d_model'],
            dropout=model_config['dropout']
        )
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_config['d_model'],
            nhead=model_config['nhead'],
            dim_feedforward=model_config['d_model'] * 4,
            dropout=model_config['dropout'],
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=model_config['num_layers']
        )
        
        # 输入投影
        self.input_projection = nn.Linear(self.sequence_dim, model_config['d_model'])
        
        # 特征编码器（与LSTM相同）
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
        
        # 输出层
        combined_dim = model_config['d_model'] + 32 + 8
        
        self.output_layer = nn.Sequential(
            nn.Linear(combined_dim, 256),
            nn.ReLU(),
            nn.Dropout(model_config['dropout']),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(model_config['dropout']),
            nn.Linear(128, self.output_dim),
            nn.Softmax(dim=-1)
        )
        
    def forward(self, sequence, word_features, temporal_features):
        # 输入投影和位置编码
        x = self.input_projection(sequence)
        x = self.pos_encoder(x)
        
        # Transformer编码
        transformer_out = self.transformer_encoder(x)
        
        # 取最后一个时间步
        sequence_features = transformer_out[:, -1, :]
        
        # 编码其他特征
        word_encoded = self.word_feature_encoder(word_features)
        temporal_encoded = self.temporal_feature_encoder(temporal_features)
        
        # 特征融合
        combined_features = torch.cat([sequence_features, word_encoded, temporal_encoded], dim=1)
        
        # 输出预测
        output = self.output_layer(combined_features)
        
        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)