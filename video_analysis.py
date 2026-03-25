# -*- coding: utf-8 -*-
"""
短视频平台用户观看数据分析
技术栈：Python + Pandas + Matplotlib
功能：数据处理、统计分析、可视化展示
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def generate_sample_data(n_records=5000):
    """
    生成模拟数据用于演示分析
    实际使用时可替换为真实数据读取
    """
    np.random.seed(42)
    
    n_users = 500
    n_videos = 200
    categories = ['娱乐', '教育', '美食', '科技', '生活', '游戏']
    
    user_ids = [f'U{str(i).zfill(4)}' for i in np.random.randint(1, n_users + 1, n_records)]
    video_ids = [f'V{str(i).zfill(4)}' for i in np.random.randint(1, n_videos + 1, n_records)]
    
    video_durations = np.random.choice([15, 30, 60, 90, 120, 180, 300], n_records)
    
    watch_durations = []
    complete_status = []
    
    for i in range(n_records):
        video_dur = video_durations[i]
        if np.random.random() < 0.15:
            watch_dur = np.random.uniform(0.5, 2.9)
        else:
            watch_dur = np.random.uniform(3, video_dur * 1.1)
        watch_durations.append(round(watch_dur, 1))
        
        if watch_dur >= video_dur * 0.9:
            complete_status.append('是')
        else:
            complete_status.append('是' if np.random.random() < 0.3 else '否')
    
    base_date = datetime(2024, 1, 1)
    publish_dates = [base_date + timedelta(days=np.random.randint(0, 60)) for _ in range(n_records)]
    
    video_categories = np.random.choice(categories, n_records)
    
    df = pd.DataFrame({
        '用户ID': user_ids,
        '视频ID': video_ids,
        '观看时长_秒': watch_durations,
        '完播状态': complete_status,
        '发布时间': publish_dates,
        '视频类别': video_categories
    })
    
    return df


def process_data(df):
    """
    数据处理模块
    1. 过滤无效观看（观看时长 < 3秒）
    2. 按视频类别聚合计算平均完播率
    """
    print("=" * 50)
    print("【数据处理】")
    print("=" * 50)
    
    total_records = len(df)
    print(f"原始数据总量：{total_records} 条")
    
    valid_df = df[df['观看时长_秒'] >= 3].copy()
    invalid_count = total_records - len(valid_df)
    print(f"无效观看记录（观看时长 < 3秒）：{invalid_count} 条")
    print(f"有效数据量：{len(valid_df)} 条")
    
    valid_df['完播标记'] = (valid_df['完播状态'] == '是').astype(int)
    
    category_stats = valid_df.groupby('视频类别').agg(
        播放量=('视频ID', 'count'),
        完播数=('完播标记', 'sum'),
        平均观看时长=('观看时长_秒', 'mean')
    ).reset_index()
    
    category_stats['完播率'] = (category_stats['完播数'] / category_stats['播放量'] * 100).round(2)
    category_stats['平均观看时长'] = category_stats['平均观看时长'].round(1)
    
    print("\n【按视频类别统计的完播率】")
    print(category_stats[['视频类别', '播放量', '完播率', '平均观看时长']].to_string(index=False))
    
    return valid_df, category_stats


def analyze_daily_trend(df):
    """
    统计分析模块
    1. 计算每日新增播放量
    2. 计算周环比变化
    """
    print("\n" + "=" * 50)
    print("【统计分析】")
    print("=" * 50)
    
    df['日期'] = df['发布时间'].dt.date
    
    daily_stats = df.groupby('日期').agg(
        播放量=('视频ID', 'count'),
        平均观看时长=('观看时长_秒', 'mean'),
        完播数=('完播标记', 'sum')
    ).reset_index()
    
    daily_stats['完播率'] = (daily_stats['完播数'] / daily_stats['播放量'] * 100).round(2)
    daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
    daily_stats = daily_stats.sort_values('日期')
    
    daily_stats['周环比变化'] = daily_stats['播放量'].pct_change(periods=7) * 100
    daily_stats['周环比变化'] = daily_stats['周环比变化'].round(2)
    
    print("\n【每日播放量统计（最近14天）】")
    recent_stats = daily_stats.tail(14)[['日期', '播放量', '完播率', '周环比变化']]
    recent_stats['日期'] = recent_stats['日期'].dt.strftime('%Y-%m-%d')
    print(recent_stats.to_string(index=False))
    
    return daily_stats


def analyze_correlation(df):
    """
    完播率与视频时长的相关性分析思路
    """
    print("\n" + "=" * 50)
    print("【完播率与视频时长的相关性分析思路】")
    print("=" * 50)
    
    analysis_text = """
    分析思路说明：
    
    1. 数据准备：
       - 将视频按时长分组（如：0-30秒、30-60秒、60-120秒、120秒以上）
       - 计算各时长区间的平均完播率
    
    2. 相关性计算方法：
       - 使用皮尔逊相关系数衡量线性相关性
       - 若相关系数接近-1，表示视频越长完播率越低（负相关）
       - 若相关系数接近0，表示无明显线性关系
       - 若相关系数接近+1，表示视频越长完播率越高（正相关，较少见）
    
    3. 可视化验证：
       - 绘制散点图观察数据分布趋势
       - 添加趋势线辅助判断
    
    4. 业务解读：
       - 若发现负相关：说明用户偏好短视频，建议控制视频时长
       - 若发现弱相关：说明时长不是决定完播的关键因素，需关注内容质量
       - 可进一步分析不同类别视频的最佳时长区间
    """
    print(analysis_text)


def create_visualization(daily_stats, category_stats):
    """
    可视化模块
    组合图表：折线图 + 堆叠柱状图
    """
    print("\n" + "=" * 50)
    print("【可视化展示】")
    print("=" * 50)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    daily_stats_recent = daily_stats.tail(30).copy()
    daily_stats_recent['日期_str'] = daily_stats_recent['日期'].dt.strftime('%m-%d')
    
    ax1.plot(daily_stats_recent['日期_str'], daily_stats_recent['播放量'], 
             marker='o', linewidth=2, markersize=4, color='#2E86AB', label='每日播放量')
    ax1.set_xlabel('日期', fontsize=12)
    ax1.set_ylabel('播放量', fontsize=12)
    ax1.set_title('每日播放量趋势图', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend(loc='upper left')
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(daily_stats_recent['日期_str'], daily_stats_recent['完播率'], 
                  marker='s', linewidth=2, markersize=4, color='#E94F37', label='完播率(%)')
    ax1_twin.set_ylabel('完播率 (%)', fontsize=12, color='#E94F37')
    ax1_twin.tick_params(axis='y', labelcolor='#E94F37')
    ax1_twin.legend(loc='upper right')
    
    categories = category_stats['视频类别'].tolist()
    complete_counts = category_stats['完播数'].tolist()
    incomplete_counts = (category_stats['播放量'] - category_stats['完播数']).tolist()
    
    x = np.arange(len(categories))
    width = 0.6
    
    bars1 = ax2.bar(x, complete_counts, width, label='完播', color='#28A745')
    bars2 = ax2.bar(x, incomplete_counts, width, bottom=complete_counts, label='未完播', color='#DC3545')
    
    ax2.set_xlabel('视频类别', fontsize=12)
    ax2.set_ylabel('播放量', fontsize=12)
    ax2.set_title('各视频类别完播情况堆叠图', fontsize=14, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.legend(loc='upper right')
    
    for i, (cc, ic) in enumerate(zip(complete_counts, incomplete_counts)):
        total = cc + ic
        rate = cc / total * 100
        ax2.annotate(f'{rate:.1f}%', 
                     xy=(i, total), 
                     ha='center', va='bottom',
                     fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('video_analysis_result.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n【图表说明】")
    print("""
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    📊 折线图（左侧）展示的核心信息：
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    • 每日播放量的时间趋势变化
    • 完播率的波动情况
    • 可识别播放高峰期和低谷期
    • 观察播放量与完播率的联动关系
    
    对运营人员的帮助：
    ✓ 识别最佳发布时间段，在高峰期增加内容投放
    ✓ 发现播放量异常波动，及时调整运营策略
    ✓ 监控完播率变化，评估内容质量趋势
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    📊 堆叠柱状图（右侧）展示的核心信息：
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    • 各视频类别的播放量分布
    • 完播与未完播的构成比例
    • 直观对比不同类别的内容表现
    • 标注各类别完播率百分比
    
    对运营人员的帮助：
    ✓ 识别高完播率类别，加大该类内容投入
    ✓ 发现低完播率类别，分析原因并优化内容
    ✓ 平衡内容结构，避免过度依赖单一类别
    ✓ 为创作者提供内容方向指导
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    """)
    
    print("图表已保存至：video_analysis_result.png")


def main():
    """
    主函数：执行完整的数据分析流程
    """
    print("\n" + "🎬 " * 20)
    print("       短视频平台用户观看数据分析报告")
    print("🎬 " * 20 + "\n")
    
    df = generate_sample_data(5000)
    
    valid_df, category_stats = process_data(df)
    
    daily_stats = analyze_daily_trend(valid_df)
    
    analyze_correlation(valid_df)
    
    create_visualization(daily_stats, category_stats)
    
    print("\n" + "=" * 50)
    print("【分析完成】")
    print("=" * 50)


if __name__ == '__main__':
    main()
