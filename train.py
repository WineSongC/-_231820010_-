import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.optim import AdamW
from torch.utils.data import DataLoader
import numpy as np
import yaml
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.data_loader import WordleDataLoader
from models.lstm_model import WordleLSTMPredictor, WordleLoss
from utils.visualization import TrainingVisualizer

class SimpleWordleTrainer:
    def __init__(self, config_path='config/config.yaml', show_plots=True):
        self.config_path = config_path
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)
        
        # 强制禁用wandb
        self.config['training']['use_wandb'] = False
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化模型
        self.model = WordleLSTMPredictor(config_path).to(self.device)
        opt_cfg = self.config['model'].get('lstm', {})
        # 使用 AdamW 优化器以获得更好的正则化效果
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=opt_cfg.get('learning_rate', 1e-3),
            weight_decay=opt_cfg.get('weight_decay', 0.0)
        )
        
        self.criterion = WordleLoss()
        self.visualizer = TrainingVisualizer()
        self.show_plots = show_plots
        # 学习率调度器（基于验证损失）
        sched_cfg = self.config.get('training', {}).get('scheduler', {})
        # 强制类型转换以防配置被解析为字符串
        factor = float(sched_cfg.get('factor', 0.5))
        patience_sched = int(sched_cfg.get('patience', 3))
        min_lr = float(sched_cfg.get('min_lr', 1e-7))
        self.scheduler = lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=factor,
            patience=patience_sched,
            min_lr=min_lr
        )
        
        # 梯度裁剪阈值
        self.grad_clip = float(self.config.get('training', {}).get('grad_clip', 1.0))

        print("初始化完成！设备:", self.device)
        print("模型参数数量:", sum(p.numel() for p in self.model.parameters()))
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc="训练中"):
            sequences = batch['sequence'].to(self.device)
            word_features = batch['word_features'].to(self.device)
            temporal_features = batch['temporal_features'].to(self.device)
            targets = batch['target'].to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs, attention_weights = self.model(sequences, word_features, temporal_features)
            loss = self.criterion(outputs, targets)
            
            loss.backward()
            # 使用配置中的梯度裁剪阈值
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.grad_clip)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate_epoch(self, val_loader):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in val_loader:
                sequences = batch['sequence'].to(self.device)
                word_features = batch['word_features'].to(self.device)
                temporal_features = batch['temporal_features'].to(self.device)
                targets = batch['target'].to(self.device)
                
                outputs, _ = self.model(sequences, word_features, temporal_features)
                loss = self.criterion(outputs, targets)
                
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def train(self):
        print("开始加载数据...")
        data_loader = WordleDataLoader(self.config_path)
        # 传入模型类型，以便 data_loader 使用 model-specific batch_size
        train_loader, val_loader, test_loader, full_data = data_loader.prepare_data('lstm')
        
        print(f"训练样本: {len(train_loader.dataset)}")
        print(f"验证样本: {len(val_loader.dataset)}")
        print(f"测试样本: {len(test_loader.dataset)}")
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        train_losses = []
        val_losses = []
        
        print("\n开始训练...")
        for epoch in range(self.config['model']['lstm']['epochs']):
            # 训练
            train_loss = self.train_epoch(train_loader)
            train_losses.append(train_loss)
            
            # 验证
            val_loss = self.validate_epoch(val_loader)
            val_losses.append(val_loss)
            
            print(f'轮次 {epoch+1}/{self.config["model"]["lstm"]["epochs"]}')
            print(f'训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}')
            
            # 早停
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # 保存最佳模型
                torch.save(self.model.state_dict(), 'models/best_lstm_model.pth')
                print(f"保存最佳模型，验证损失: {val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.config['model']['lstm']['patience']:
                    print("早停触发！")
                    break
            # 调整学习率（基于验证损失）
            self.scheduler.step(val_loss)
        
        # 可视化训练过程（可选）
        if self.show_plots:
            self.visualizer.plot_training_curves(train_losses, val_losses)
        
        # 加载最佳模型进行测试
        self.model.load_state_dict(torch.load('models/best_lstm_model.pth'))
        test_loss = self.validate_epoch(test_loader)
        print(f'最终测试损失: {test_loss:.4f}')
        
        return test_loss

if __name__ == "__main__":
    # 确保模型目录存在
    os.makedirs('models', exist_ok=True)
    
    trainer = SimpleWordleTrainer()
    test_loss = trainer.train()
    
    print(f"\n训练完成！最终测试损失: {test_loss:.4f}")
    print("模型已保存至: models/best_lstm_model.pth")