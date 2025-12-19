# -*- coding: utf-8 -*-
"""
Created on Fri Dec 19 10:41:57 2025

@author: 31335
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 读取数据，指定第二行为列名
data = pd.read_excel('2023_MCM_Problem_C_Data.xlsx', header=1)

# 清理列名（删除多余的空格）
data.columns = data.columns.str.strip()

# 查看列名和前几行数据
print("列名:", data.columns.tolist())
print("\n前5行数据:")
print(data.head())

# 尝试次数列名（根据文件内容分析）
# 从文件内容看，尝试次数列的格式是：
# 1 try, 2 tries, 3 tries, 4 tries, 5 tries, 6 tries, 7 or more tries (X)

# 查找尝试次数相关的列
try_cols = []
for col in data.columns:
    col_lower = str(col).lower()
    if 'try' in col_lower or 'tries' in col_lower:
        try_cols.append(col)
        print(f"找到尝试次数列: {col}")

# 手动检查并确认列名
# 根据文件内容，我手动列出尝试次数列名
tries_columns_manual = [
    '1 try', '2 tries', '3 tries', '4 tries', '5 tries', '6 tries', '7 or more tries (X)'
]

# 使用手动列名，如果存在的话
actual_columns = []
for col in tries_columns_manual:
    if col in data.columns:
        actual_columns.append(col)
    else:
        # 如果列名不完全匹配，尝试查找相似的列
        for data_col in data.columns:
            if col.split()[0] in data_col:
                actual_columns.append(data_col)
                print(f"使用替代列名: {data_col} 代替 {col}")
                break

# 如果手动列名没找到，使用自动找到的列
if not actual_columns:
    actual_columns = try_cols

print(f"\n使用的尝试次数列: {actual_columns}")

# 计算平均尝试次数
def calculate_avg_tries(row):
    total_players = 0
    weighted_sum = 0
    
    # 用于跟踪是否找到了正确的列
    found_cols = {}
    
    # 处理1-6次尝试
    for i in range(1, 7):
        # 查找匹配的列
        for col in actual_columns:
            col_lower = str(col).lower()
            if (str(i) in col_lower and ('try' in col_lower or 'tries' in col_lower) 
                and 'more' not in col_lower and 'x' not in col_lower):
                try:
                    players = float(row[col])
                    total_players += players
                    weighted_sum += players * i
                    found_cols[i] = col
                    break
                except:
                    pass
    
    # 处理7次或更多尝试
    for col in actual_columns:
        col_lower = str(col).lower()
        if ('7' in col_lower or 'more' in col_lower or 'x' in col_lower):
            try:
                players_7plus = float(row[col])
                total_players += players_7plus
                weighted_sum += players_7plus * 7
                found_cols[7] = col
                break
            except:
                pass
    
    # 避免除以零
    if total_players == 0:
        return 0
    
    return weighted_sum / total_players

# 应用函数计算平均尝试次数
data['Avg_Tries'] = data.apply(calculate_avg_tries, axis=1)

# 查找报告结果数列
reported_col = None
for col in data.columns:
    if 'reported' in str(col).lower():
        reported_col = col
        break

if reported_col:
    total_reported = data[reported_col].sum()
else:
    # 如果没找到，使用第一列数值数据作为近似
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        total_reported = data[numeric_cols[0]].sum()
        print(f"警告: 未找到报告结果数列，使用 {numeric_cols[0]} 作为替代")
    else:
        total_reported = len(data)
        print("警告: 未找到数值列，使用数据行数作为报告结果数")

# 计算描述性统计
print("\n" + "="*50)
print("描述性统计:")
print("="*50)
print(f"数据集大小: {len(data)} 个单词")
print(f"总报告结果数: {total_reported:,}")
print(f"平均尝试次数 - 平均值: {data['Avg_Tries'].mean():.2f}")
print(f"平均尝试次数 - 中位数: {data['Avg_Tries'].median():.2f}")
print(f"平均尝试次数 - 最小值: {data['Avg_Tries'].min():.2f}")
print(f"平均尝试次数 - 最大值: {data['Avg_Tries'].max():.2f}")
print(f"平均尝试次数 - 标准差: {data['Avg_Tries'].std():.2f}")

# 创建可视化图表 - 平均尝试次数的分布直方图
plt.figure(figsize=(14, 8))

# 创建直方图
n, bins, patches = plt.hist(data['Avg_Tries'], bins=30, edgecolor='black', alpha=0.7, color='skyblue')

# 添加统计信息
mean_val = data['Avg_Tries'].mean()
median_val = data['Avg_Tries'].median()
plt.axvline(mean_val, color='red', linestyle='dashed', linewidth=2, label=f'平均值: {mean_val:.2f}')
plt.axvline(median_val, color='green', linestyle='dashed', linewidth=2, label=f'中位数: {median_val:.2f}')

# 添加标题和标签（现在应该能正确显示中文）
plt.title('Wordle游戏单词难度分布\n(平均尝试次数直方图)', fontsize=16, fontweight='bold')
plt.xlabel('平均尝试次数', fontsize=12)
plt.ylabel('单词数量', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend()

# 添加文本框显示统计摘要
stats_text = f"""统计摘要:
单词总数: {len(data)}
总报告结果数: {total_reported:,}
平均尝试次数:
  平均值: {data['Avg_Tries'].mean():.2f}
  中位数: {data['Avg_Tries'].median():.2f}
  最小值: {data['Avg_Tries'].min():.2f}
  最大值: {data['Avg_Tries'].max():.2f}
  标准差: {data['Avg_Tries'].std():.2f}
"""
plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
         fontsize=10, verticalalignment='top', 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

# 在直方图上添加频率标签（只显示较大的频数）
for i in range(len(patches)):
    if n[i] > len(data) * 0.02:  # 只显示频数大于总单词数2%的标签
        plt.text(patches[i].get_x() + patches[i].get_width()/2, 
                n[i] + 0.5, 
                str(int(n[i])), 
                ha='center', va='bottom', fontsize=8)

# 调整布局
plt.tight_layout()

# 保存图表
plt.savefig('wordle_difficulty_distribution.png', dpi=300, bbox_inches='tight')

# 显示图表
plt.show()

# 找出最简单和最难的单词
# 首先确保Word列存在
word_col = None
for col in data.columns:
    if 'word' in str(col).lower():
        word_col = col
        break

if word_col:
    easiest_idx = data['Avg_Tries'].idxmin()
    hardest_idx = data['Avg_Tries'].idxmax()
    
    print("\n" + "="*50)
    print("单词难度分析:")
    print("="*50)
    print(f"最简单的单词: '{data.loc[easiest_idx, word_col]}' (平均尝试次数: {data.loc[easiest_idx, 'Avg_Tries']:.2f})")
    print(f"最难的单词: '{data.loc[hardest_idx, word_col]}' (平均尝试次数: {data.loc[hardest_idx, 'Avg_Tries']:.2f})")
    
    # 显示前5个最简单和最难的单词
    print("\n前5个最简单的单词:")
    easiest_words = data.nsmallest(5, 'Avg_Tries')[[word_col, 'Avg_Tries']].reset_index(drop=True)
    for i, row in easiest_words.iterrows():
        print(f"  {i+1}. {row[word_col]}: {row['Avg_Tries']:.2f}")
    
    print("\n前5个最难的单词:")
    hardest_words = data.nlargest(5, 'Avg_Tries')[[word_col, 'Avg_Tries']].reset_index(drop=True)
    for i, row in hardest_words.iterrows():
        print(f"  {i+1}. {row[word_col]}: {row['Avg_Tries']:.2f}")
else:
    print("警告: 未找到单词列")

# 如果图表仍然显示乱码，尝试使用不同的字体
print("\n如果图表标题仍然显示乱码，请尝试以下方法之一:")
print("1. 安装中文字体")
print("2. 使用英文标题（将代码中的中文标题改为英文）")
print("3. 在代码开头添加以下设置:")
print("   import matplotlib")
print("   matplotlib.font_manager.fontManager.addfont('路径/到/字体文件.ttf')")
print("   font_name = matplotlib.font_manager.FontProperties(fname='路径/到/字体文件.ttf').get_name()")
print("   matplotlib.rc('font', family=font_name)")