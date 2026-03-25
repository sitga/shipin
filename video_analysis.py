"""
短视频平台用户观看数据分析
技术栈：Python + Pandas + Matplotlib

数据字段说明：
- 用户ID：观看用户的唯一标识
- 视频ID：视频的唯一标识
- 观看时长（秒）：用户观看视频的时长
- 完播状态（是/否）：用户是否完整观看视频
- 发布时间：视频发布的日期时间
- 视频类别：视频的分类标签
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def generate_sample_data(n_records=5000, start_date='2024-01-01', days=30):
    """
    生成模拟短视频平台用户观看数据
    
    参数：
        n_records: 生成的记录数
        start_date: 数据起始日期
        days: 数据跨度天数
    
    返回：
        DataFrame: 包含所有字段的模拟数据
    """
    np.random.seed(42)
    
    # 定义视频类别
    categories = ['娱乐', '美食', '科技', '教育', '生活', '运动', '音乐', '游戏']
    
    # 生成基础数据
    data = {
        '用户ID': [f'U{str(i).zfill(6)}' for i in np.random.randint(1, 1000, n_records)],
        '视频ID': [f'V{str(i).zfill(6)}' for i in np.random.randint(1, 500, n_records)],
        '视频类别': np.random.choice(categories, n_records),
        '视频时长_秒': np.random.choice([15, 30, 60, 120, 180, 300], n_records, 
                                       p=[0.3, 0.25, 0.2, 0.15, 0.07, 0.03]),
    }
    
    # 生成发布时间（最近30天）
    base_date = datetime.strptime(start_date, '%Y-%m-%d')
    publish_dates = [base_date + timedelta(days=np.random.randint(0, days),
                                           hours=np.random.randint(0, 24),
                                           minutes=np.random.randint(0, 60)) 
                     for _ in range(n_records)]
    data['发布时间'] = publish_dates
    
    # 生成观看时长（部分为无效观看<3秒）
    watch_durations = []
    completion_status = []
    
    for i in range(n_records):
        video_duration = data['视频时长_秒'][i]
        
        # 10%的概率为无效观看（<3秒）
        if np.random.random() < 0.1:
            watch_time = np.random.uniform(0.5, 2.9)
            completed = False
        else:
            # 有效观看时长，基于视频时长生成
            # 使用Beta分布，alpha=2, beta=3 表示多数人看不完但也不会只看一点点
            completion_rate = np.random.beta(2, 3)
            watch_time = video_duration * completion_rate
            # 观看超过90%视为完播
            completed = completion_rate >= 0.9
        
        watch_durations.append(round(watch_time, 2))
        completion_status.append('是' if completed else '否')
    
    data['观看时长_秒'] = watch_durations
    data['完播状态'] = completion_status
    
    df = pd.DataFrame(data)
    df['发布日期'] = df['发布时间'].dt.date
    
    return df


def process_data(df):
    """
    数据处理：过滤无效观看，按视频类别聚合计算平均完播率
    
    参数：
        df: 原始数据DataFrame
    
    返回：
        tuple: (过滤后的数据, 类别完播率统计)
    """
    print("=" * 60)
    print("【数据处理阶段】")
    print("=" * 60)
    
    # 原始数据统计
    print(f"\n原始数据总量: {len(df)} 条")
    
    # 定义并过滤无效观看（观看时长 < 3秒）
    invalid_count = len(df[df['观看时长_秒'] < 3])
    df_valid = df[df['观看时长_秒'] >= 3].copy()
    
    print(f"无效观看记录（<3秒）: {invalid_count} 条 ({invalid_count/len(df)*100:.2f}%)")
    print(f"有效观看记录: {len(df_valid)} 条 ({len(df_valid)/len(df)*100:.2f}%)")
    
    # 查看完播状态分布
    completion_counts = df_valid['完播状态'].value_counts()
    print(f"\n完播状态分布：")
    for status, count in completion_counts.items():
        print(f"  {status}: {count} 条 ({count/len(df_valid)*100:.2f}%)")
    
    # 按视频类别聚合计算平均完播率
    category_stats = df_valid.groupby('视频类别').agg({
        '完播状态': lambda x: (x == '是').sum() / len(x) * 100,  # 完播率百分比
        '观看时长_秒': 'mean',  # 平均观看时长
        '视频ID': 'count'  # 播放次数
    }).round(2)
    
    category_stats.columns = ['完播率_%', '平均观看时长_秒', '播放次数']
    category_stats = category_stats.sort_values('完播率_%', ascending=False)
    
    print("\n【各视频类别完播率统计】")
    print(category_stats)
    
    return df_valid, category_stats


def analyze_daily_stats(df):
    """
    统计分析：计算每日新增播放量及周环比变化
    
    参数：
        df: 有效数据DataFrame
    
    返回：
        DataFrame: 每日统计指标
    """
    print("\n" + "=" * 60)
    print("【统计分析阶段】")
    print("=" * 60)
    
    # 按日期聚合统计
    daily_stats = df.groupby('发布日期').agg({
        '视频ID': 'count',  # 每日播放量
        '完播状态': lambda x: (x == '是').sum(),  # 每日完播数
        '观看时长_秒': 'sum'  # 每日总观看时长
    }).reset_index()
    
    daily_stats.columns = ['日期', '播放量', '完播数', '总观看时长_秒']
    daily_stats['日期'] = pd.to_datetime(daily_stats['日期'])
    daily_stats = daily_stats.sort_values('日期')
    
    # 计算完播率
    daily_stats['完播率_%'] = (daily_stats['完播数'] / daily_stats['播放量'] * 100).round(2)
    
    # 计算周环比变化（与7天前比较）
    daily_stats['播放量_周环比_%'] = daily_stats['播放量'].pct_change(periods=7) * 100
    daily_stats['完播率_周环比_%'] = daily_stats['完播率_%'].pct_change(periods=7) * 100
    
    # 标记周几
    daily_stats['星期'] = daily_stats['日期'].dt.day_name()
    weekday_map = {'Monday': '周一', 'Tuesday': '周二', 'Wednesday': '周三', 
                   'Thursday': '周四', 'Friday': '周五', 'Saturday': '周六', 'Sunday': '周日'}
    daily_stats['星期'] = daily_stats['星期'].map(weekday_map)
    
    print("\n【每日播放量及周环比变化】")
    display_cols = ['日期', '星期', '播放量', '完播率_%', '播放量_周环比_%']
    print(daily_stats[display_cols].to_string(index=False))
    
    return daily_stats


def analyze_completion_correlation(df):
    """
    完播率与视频时长的相关性分析思路说明
    
    参数：
        df: 有效数据DataFrame
    """
    print("\n" + "=" * 60)
    print("【完播率与视频时长的相关性分析思路】")
    print("=" * 60)
    
    # 计算实际相关系数
    df['完播状态_数值'] = (df['完播状态'] == '是').astype(int)
    correlation = df['视频时长_秒'].corr(df['完播状态_数值'])
    
    analysis_text = f"""
1. 数据准备：
   - 将完播状态（是/否）转换为数值（1/0）
   - 按视频时长分组，计算各时长区间的平均完播率

2. 相关性计算方法：
   - 使用皮尔逊相关系数衡量线性相关性
   - 实际计算得到的相关系数: {correlation:.4f}
   
3. 结果解读：
   - 相关系数范围：-1 到 1
   - 当前相关系数为{correlation:.4f}，表示{"强" if abs(correlation) > 0.5 else "中等" if abs(correlation) > 0.3 else "弱"}相关
   - {"负相关：视频时长越长，完播率越低" if correlation < -0.1 else "正相关：视频时长越长，完播率越高" if correlation > 0.1 else "相关性不明显"}

4. 业务洞察：
   - 短视频（15-30秒）通常完播率较高，适合快速传播
   - 长视频（>60秒）完播率较低，但可能带来更深度的用户 engagement
   - 建议根据内容类型选择合适的视频时长
"""
    print(analysis_text)
    
    # 按视频时长分组统计
    duration_stats = df.groupby('视频时长_秒').agg({
        '完播状态_数值': 'mean',
        '视频ID': 'count'
    }).round(4)
    duration_stats.columns = ['完播率', '样本数']
    duration_stats['完播率_%'] = (duration_stats['完播率'] * 100).round(2)
    
    print("\n【不同视频时长的完播率分布】")
    print(duration_stats[['完播率_%', '样本数']])
    
    return duration_stats


def create_visualization(daily_stats, category_stats, df_valid):
    """
    可视化：使用折线图 + 堆叠柱状图组合展示
    
    参数：
        daily_stats: 每日统计数据
        category_stats: 类别统计数据
        df_valid: 有效数据
    """
    print("\n" + "=" * 60)
    print("【数据可视化阶段】")
    print("=" * 60)
    
    fig = plt.figure(figsize=(16, 12))
    
    # ========== 图表1：折线图 - 每日播放量趋势 ==========
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(daily_stats['日期'], daily_stats['播放量'], 
             marker='o', linewidth=2, markersize=6, color='#2E86AB', label='每日播放量')
    ax1.fill_between(daily_stats['日期'], daily_stats['播放量'], alpha=0.3, color='#2E86AB')
    
    # 添加趋势线
    z = np.polyfit(range(len(daily_stats)), daily_stats['播放量'], 1)
    p = np.poly1d(z)
    ax1.plot(daily_stats['日期'], p(range(len(daily_stats))), 
             "--", color='red', alpha=0.7, label='趋势')
    
    ax1.set_xlabel('日期', fontsize=11)
    ax1.set_ylabel('播放量', fontsize=11)
    ax1.set_title('每日播放量趋势（折线图）', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # ========== 图表2：折线图 - 完播率趋势 ==========
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(daily_stats['日期'], daily_stats['完播率_%'], 
             marker='s', linewidth=2, markersize=6, color='#A23B72', label='完播率(%)')
    ax2.axhline(y=daily_stats['完播率_%'].mean(), color='orange', 
                linestyle='--', alpha=0.7, label=f'平均值: {daily_stats["完播率_%"].mean():.1f}%')
    
    ax2.set_xlabel('日期', fontsize=11)
    ax2.set_ylabel('完播率 (%)', fontsize=11)
    ax2.set_title('每日完播率趋势（折线图）', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # ========== 图表3：堆叠柱状图 - 各类别播放构成 ==========
    ax3 = plt.subplot(2, 2, 3)
    
    # 准备堆叠数据：按类别和完播状态分组
    category_completion = df_valid.groupby(['视频类别', '完播状态']).size().unstack(fill_value=0)
    category_completion = category_completion.reindex(category_stats.index)
    
    # 确保列存在
    if '是' not in category_completion.columns:
        category_completion['是'] = 0
    if '否' not in category_completion.columns:
        category_completion['否'] = 0
    
    colors = ['#F18F01', '#C73E1D']
    
    bars1 = ax3.bar(category_completion.index, category_completion['是'], 
                    color=colors[0], label='完播', alpha=0.85)
    bars2 = ax3.bar(category_completion.index, category_completion['否'], 
                    bottom=category_completion['是'], color=colors[1], label='未完播', alpha=0.85)
    
    ax3.set_xlabel('视频类别', fontsize=11)
    ax3.set_ylabel('播放次数', fontsize=11)
    ax3.set_title('各类别视频完播情况（堆叠柱状图）', fontsize=13, fontweight='bold')
    ax3.legend(loc='upper right')
    ax3.tick_params(axis='x', rotation=45)
    
    # 在柱子上添加完播率标签
    for i, (idx, row) in enumerate(category_completion.iterrows()):
        total = row.sum()
        if total > 0:
            completion_rate = row['是'] / total * 100
            ax3.text(i, total + max(category_completion.sum(axis=1)) * 0.02, 
                    f'{completion_rate:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # ========== 图表4：堆叠柱状图 - 每日播放构成 ==========
    ax4 = plt.subplot(2, 2, 4)
    
    # 按日期和完播状态分组
    daily_completion = df_valid.groupby(['发布日期', '完播状态']).size().unstack(fill_value=0)
    daily_completion.index = pd.to_datetime(daily_completion.index)
    daily_completion = daily_completion.sort_index()
    
    # 确保列存在
    if '是' not in daily_completion.columns:
        daily_completion['是'] = 0
    if '否' not in daily_completion.columns:
        daily_completion['否'] = 0
    
    # 选择部分日期展示（避免过于密集）
    if len(daily_completion) > 15:
        step = len(daily_completion) // 10
        daily_completion_display = daily_completion.iloc[::step]
    else:
        daily_completion_display = daily_completion
    
    x_pos = range(len(daily_completion_display))
    dates_labels = [d.strftime('%m-%d') for d in daily_completion_display.index]
    
    ax4.bar(x_pos, daily_completion_display['是'], color='#06A77D', label='完播', alpha=0.85)
    ax4.bar(x_pos, daily_completion_display['否'], bottom=daily_completion_display['是'], 
            color='#D62828', label='未完播', alpha=0.85)
    
    ax4.set_xlabel('日期', fontsize=11)
    ax4.set_ylabel('播放次数', fontsize=11)
    ax4.set_title('每日播放完播构成（堆叠柱状图）', fontsize=13, fontweight='bold')
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(dates_labels, rotation=45, ha='right')
    ax4.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig('video_analysis_report.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.show()
    
    print("\n图表已保存为: video_analysis_report.png")
    
    # 输出图表说明
    print("\n" + "=" * 60)
    print("【图表说明】")
    print("=" * 60)
    
    explanation = """
┌─────────────────────────────────────────────────────────────┐
│ 图表1：每日播放量趋势（折线图）                                │
├─────────────────────────────────────────────────────────────┤
│ 核心信息：                                                   │
│ • 展示播放量随时间的波动趋势                                  │
│ • 红色虚线表示整体趋势方向                                    │
│ • 帮助识别流量高峰期和低谷期                                  │
├─────────────────────────────────────────────────────────────┤
│ 对运营的帮助：                                               │
│ • 识别最佳发布时间，在流量高峰期推送内容                       │
│ • 发现异常波动，及时调整运营策略                              │
│ • 评估运营活动效果                                           │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 图表2：每日完播率趋势（折线图）                                │
├─────────────────────────────────────────────────────────────┤
│ 核心信息：                                                   │
│ • 展示完播率的时间变化                                       │
│ • 橙色虚线表示平均完播率水平                                  │
│ • 反映内容质量的变化趋势                                      │
├─────────────────────────────────────────────────────────────┤
│ 对运营的帮助：                                               │
│ • 监控内容质量，完播率下降需及时调整                          │
│ • 对比不同时间段的完播率，优化内容策略                        │
│ • 评估内容改版效果                                           │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 图表3：各类别视频完播情况（堆叠柱状图）                        │
├─────────────────────────────────────────────────────────────┤
│ 核心信息：                                                   │
│ • 展示不同类别视频的播放总量                                  │
│ • 黄色部分=完播，红色部分=未完播                              │
│ • 柱顶数字标注各类别的完播率                                  │
├─────────────────────────────────────────────────────────────┤
│ 对运营的帮助：                                               │
│ • 识别高完播率类别，加大该类内容投入                          │
│ • 发现低完播率类别，分析原因并优化                            │
│ • 制定差异化内容策略                                         │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│ 图表4：每日播放完播构成（堆叠柱状图）                          │
├─────────────────────────────────────────────────────────────┤
│ 核心信息：                                                   │
│ • 展示每日播放中完播与未完播的构成比例                        │
│ • 绿色=完播，红色=未完播                                      │
│ • 直观展示每日内容质量分布                                    │
├─────────────────────────────────────────────────────────────┤
│ 对运营的帮助：                                               │
│ • 追踪每日内容质量变化                                       │
│ • 识别完播率异常的日子，复盘原因                              │
│ • 优化发布节奏和内容组合                                     │
└─────────────────────────────────────────────────────────────┘
"""
    print(explanation)


def main():
    """
    主函数：执行完整的数据分析流程
    """
    print("\n" + "=" * 70)
    print("       短视频平台用户观看数据分析系统")
    print("=" * 70)
    
    # 1. 生成模拟数据
    print("\n[1/5] 正在生成模拟数据...")
    df = generate_sample_data(n_records=5000, start_date='2024-01-01', days=30)
    print(f"✓ 已生成 {len(df)} 条模拟数据")
    print(f"\n数据预览：")
    print(df.head(10).to_string(index=False))
    
    # 2. 数据处理
    print("\n[2/5] 数据处理中...")
    df_valid, category_stats = process_data(df)
    
    # 3. 统计分析
    print("\n[3/5] 统计分析中...")
    daily_stats = analyze_daily_stats(df_valid)
    
    # 4. 相关性分析
    print("\n[4/5] 相关性分析中...")
    duration_stats = analyze_completion_correlation(df_valid)
    
    # 5. 可视化
    print("\n[5/5] 生成可视化图表...")
    create_visualization(daily_stats, category_stats, df_valid)
    
    print("\n" + "=" * 70)
    print("              数据分析完成！")
    print("=" * 70)
    
    return df, df_valid, daily_stats, category_stats


if __name__ == "__main__":
    df, df_valid, daily_stats, category_stats = main()
