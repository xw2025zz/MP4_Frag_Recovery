#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MP4 Fragment Recovery - Statistical Analysis Script
针对论文第三章提出的三个假设进行统计检验：
H1: 碎片化严重程度效应 (Friedman + 事后Wilcoxon)
H2: 验证准确性 (Cohen's Kappa 模板)
H3: Moov位置效应 (Wilcoxon 符号秩检验)
"""

import pandas as pd
import numpy as np
from scipy import stats
from itertools import combinations
import re
import os


# ==================== 1. 数据加载与清洗 ====================

def parse_decode_rate(row):
    """
    解析解码成功率。处理以下情况：
    - 正常: "14850/14850" -> 1.0
    - 失败: "?/14850" -> 0.0
    - 异常纯数字: "374041" -> 尝试从Notes提取frame ratio，否则0
    - Notes含frame ratio: "frame ratio 0.938 < 0.95" -> 0.938
    """
    val = str(row['Decoded_Frames/Expected_Frames']).strip()
    notes = str(row['Notes'])
    
    # 情况1: 正常分数格式
    if '/' in val and '?' not in val:
        try:
            decoded, expected = val.split('/')
            d, e = float(decoded), float(expected)
            if e > 0:
                return d / e
        except ValueError:
            pass
    
    # 情况2: 包含问号 -> 完全失败
    if '?' in val:
        return 0.0
    
    # 情况3: 异常纯数字 (如 374041) 或空值 -> 从Notes提取frame ratio
    m = re.search(r'frame\s*ratio\s+([0-9.]+)', notes, re.IGNORECASE)
    if m:
        return float(m.group(1))
    
    # 情况4: 明确错误关键词
    error_keywords = ['Recovery failed', 'Invalid data', 'no frame', 'Error opening']
    if any(kw in notes for kw in error_keywords):
        return 0.0
    
    # 兜底: 无法解析 -> 0
    return 0.0


def load_and_prepare_data(filepath):
    """加载Excel并构造分析所需的所有衍生字段"""
    df = pd.read_excel(filepath)
    
    # 基础字段
    df['decode_rate'] = df.apply(parse_decode_rate, axis=1)
    df['full_pass'] = ((df['L1_Pass']=='Y') & (df['L2_Pass']=='Y') & (df['L3_Pass']=='Y')).astype(int)
    
    # 从Sample_ID提取样本编号和Level
    df['sample_num'] = df['Sample_ID'].str.extract(r'(\d+)').astype(int)
    df['Level'] = df['Sample_ID'].str.extract(r'_([A-E])_')
    
    # 配对ID: (1,2)->0, (3,4)->1, ...  同一视频、同一分辨率、不同moov位置
    df['pair_id'] = (df['sample_num'] - 1) // 2
    
    # Moov位置 (从输出文件路径推断)
    df['moov'] = df['Rebuilt_File'].apply(
        lambda x: 'back' if 'back' in str(x) else 'front' if 'front' in str(x) else 'unknown'
    )
    
    # 视频标识 (用于Friedman检验的对象ID)
    # 提取 video_name_resolution，如 "bunny_1080p"
    df['video_id'] = df['Rebuilt_File'].str.extract(r'rebuilt_([a-z]+_[0-9]+p)')[0]
    
    return df


# ==================== 2. Hypothesis 3: Moov Placement Effect ====================

def test_moov_placement(df, metric='decode_rate'):
    """
    Wilcoxon 符号秩检验 (配对样本)
    对每一层Mode，比较 back vs front
    """
    print("=" * 70)
    print("HYPOTHESIS 3: Moov Box Placement Effect")
    print("Test: Wilcoxon Signed-Rank Test (paired, two-tailed)")
    print("Metric:", metric)
    print("=" * 70)
    
    results = []
    
    for mode in ['A', 'B', 'C', 'D', 'E']:
        mode_df = df[df['Level'] == mode].copy()
        
        # 透视为配对格式: 行=pair_id, 列=moov位置
        pivot = mode_df.pivot_table(index='pair_id', columns='moov', values=metric, aggfunc='first')
        
        if 'back' not in pivot.columns or 'front' not in pivot.columns:
            print(f"\nMode {mode}: 缺少back或front数据，跳过")
            continue
        
        # 只保留配对完整的
        paired = pivot.dropna(subset=['back', 'front'])
        n = len(paired)
        
        if n < 3:
            print(f"\nMode {mode}: 有效配对数不足 (n={n})，跳过")
            continue
        
        back_vals = paired['back'].values
        front_vals = paired['front'].values
        
        # Wilcoxon检验
        # zero_method='wilcox' 处理差值为0的情况
        statistic, p_value = stats.wilcoxon(back_vals, front_vals, 
                                            alternative='two-sided', 
                                            zero_method='wilcox')
        
        # 效应量: rank-biserial correlation (r_rb)
        # 基于正态近似
        mean_W = n * (n + 1) / 4
        std_W = np.sqrt(n * (n + 1) * (2 * n + 1) / 24)
        # 避免除零
        if std_W > 0:
            z_score = (statistic - mean_W) / std_W
            r_rb = z_score / np.sqrt(n)
        else:
            r_rb = 0.0
        
        # 判断显著性
        sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
        
        results.append({
            'Mode': mode,
            'n_pairs': n,
            'back_median': np.median(back_vals),
            'front_median': np.median(front_vals),
            'W_statistic': statistic,
            'p_value': p_value,
            'z_score': z_score,
            'r_rb': r_rb,
            'significance': sig
        })
        
        print(f"\nMode {mode} ({mode_df['Level'].iloc[0]}): n={n} pairs")
        print(f"  back  median = {np.median(back_vals):.3f}")
        print(f"  front median = {np.median(front_vals):.3f}")
        print(f"  Wilcoxon W   = {statistic:.1f}, p = {p_value:.4f} [{sig}]")
        print(f"  Effect size  = r_rb = {r_rb:.3f}")
        
        # 补充效应量解释
        abs_r = abs(r_rb)
        if abs_r < 0.1:
            eff_desc = "negligible"
        elif abs_r < 0.3:
            eff_desc = "small"
        elif abs_r < 0.5:
            eff_desc = "medium"
        else:
            eff_desc = "large"
        print(f"  Interpretation: {eff_desc} effect")
    
    return pd.DataFrame(results)


# ==================== 3. Hypothesis 1: Fragmentation Severity ====================

def test_fragmentation_severity(df, metric='decode_rate'):
    """
    Friedman 检验: 比较5个Mode (A-E) 之间的差异
    对象: 每个 video_id (如 bunny_1080p_back) 作为一个重复测量对象
    """
    print("\n" + "=" * 70)
    print("HYPOTHESIS 1: Fragmentation Severity Effect")
    print("Test: Friedman Test (non-parametric repeated-measures)")
    print("Metric:", metric)
    print("=" * 70)
    
    # 构建宽格式: 行=sample_num, 列=Level, 值=metric
    # 注意: 每个sample_num是一个独立的"对象"
    pivot = df.pivot_table(index='sample_num', columns='Level', values=metric, aggfunc='first')
    
    # 检查缺失模式
    print("\n各Level有效样本数:")
    print(pivot.count())
    
    # Friedman检验要求完整数据 (listwise deletion)
    # 找出在至少3个Level下有数据的对象（标准Friedman要求全部，但这里放宽以保留更多数据）
    # 严格做法：要求所有5个Level都有数据
    complete_cases = pivot.dropna()
    n_complete = len(complete_cases)
    
    print(f"\n完整案例数 (所有5个Level都有数据): {n_complete} / {len(pivot)}")
    
    if n_complete >= 3:
        # 标准Friedman检验
        arrays = [complete_cases[c].values for c in ['A', 'B', 'C', 'D', 'E'] if c in complete_cases.columns]
        stat, p_value = stats.friedmanchisquare(*arrays)
        
        print(f"\n--- Friedman Test (Complete Cases, n={n_complete}) ---")
        print(f"χ²({len(arrays)-1}) = {stat:.3f}")
        print(f"p-value = {p_value:.4f}")
        sig = "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns"
        print(f"Significance: {sig}")
        
        # 事后两两比较 (Wilcoxon + Bonferroni)
        if p_value < 0.05:
            print("\n--- Post-hoc Pairwise Comparisons (Wilcoxon + Bonferroni) ---")
            levels = ['A', 'B', 'C', 'D', 'E']
            pairs = list(combinations(levels, 2))
            n_comparisons = len(pairs)
            alpha_adj = 0.05 / n_comparisons
            
            print(f"Number of comparisons: {n_comparisons}")
            print(f"Bonferroni-adjusted α: {alpha_adj:.4f}")
            print("-" * 50)
            
            posthoc_results = []
            for m1, m2 in pairs:
                v1 = complete_cases[m1].values
                v2 = complete_cases[m2].values
                w_stat, w_p = stats.wilcoxon(v1, v2, alternative='two-sided', zero_method='wilcox')
                
                # 效应量
                diffs = v1 - v2
                n_p = len(diffs)
                mean_W = n_p * (n_p + 1) / 4
                std_W = np.sqrt(n_p * (n_p + 1) * (2 * n_p + 1) / 24)
                z = (w_stat - mean_W) / std_W if std_W > 0 else 0
                r = z / np.sqrt(n_p)
                
                sig_post = "***" if w_p < alpha_adj else "**" if w_p < 0.01 else "*" if w_p < 0.05 else "ns"
                
                print(f"{m1} vs {m2}: W={w_stat:.1f}, p={w_p:.4f}, r={r:.3f} [{sig_post}]")
                posthoc_results.append({
                    'comparison': f"{m1}_vs_{m2}",
                    'W': w_stat,
                    'p': w_p,
                    'p_adjusted_threshold': alpha_adj,
                    'r': r,
                    'significance': sig_post
                })
            
            return stat, p_value, pd.DataFrame(posthoc_results)
        else:
            print("\nFriedman检验不显著，跳过事后比较")
            return stat, p_value, None
    else:
        print(f"\n完整案例不足 (n={n_complete})，无法进行标准Friedman检验")
        print("建议: 检查数据缺失模式，或考虑对共同Level子集进行分析")
        return None, None, None


# ==================== 4. Hypothesis 2: Verification Accuracy (Kappa) ====================

def generate_kappa_template(df, output_path='expert_labels_template.csv', n_samples=36):
    """
    生成Cohen's Kappa所需的人工标注模板
    随机抽取n_samples个样本，等待专家填标签
    """
    print("\n" + "=" * 70)
    print("HYPOTHESIS 2: Verification Accuracy (Cohen's Kappa)")
    print("=" * 70)
    
    # 随机抽取样本（固定随机种子保证可重复）
    np.random.seed(42)
    if len(df) > n_samples:
        sampled = df.sample(n=n_samples)[['Sample_ID', 'Level', 'L1_Pass', 'L2_Pass', 
                                          'L3_Pass', 'full_pass', 'decode_rate', 'Notes']]
    else:
        sampled = df[['Sample_ID', 'Level', 'L1_Pass', 'L2_Pass', 
                      'L3_Pass', 'full_pass', 'decode_rate', 'Notes']]
    
    # 添加专家标注列（初始为空）
    sampled['expert_label'] = ''  # 请专家填: 1=通过, 0=失败
    
    sampled.to_csv(output_path, index=False)
    print(f"\n已生成专家标注模板: {os.path.abspath(output_path)}")
    print(f"样本数: {len(sampled)}")
    print("\n请专家根据原始视频和重建视频手动判定 (1=可用, 0=不可用)，")
    print("保存后运行 test_kappa() 计算一致性。")
    
    return sampled


def test_kappa(template_path='expert_labels_template.csv'):
    """
    计算Cohen's Kappa (需先完成人工标注)
    """
    if not os.path.exists(template_path):
        print(f"文件不存在: {template_path}")
        print("请先运行 generate_kappa_template() 生成模板并完成人工标注")
        return None
    
    labeled = pd.read_csv(template_path)
    
    # 检查是否已完成标注
    if labeled['expert_label'].isna().all() or (labeled['expert_label'] == '').all():
        print("专家标注尚未完成！请在CSV文件的'expert_label'列填入0或1")
        return None
    
    labeled = labeled.dropna(subset=['expert_label'])
    labeled['expert_label'] = labeled['expert_label'].astype(int)
    
    auto = labeled['full_pass'].values
    expert = labeled['expert_label'].values
    
    # 计算Kappa
    kappa = cohen_kappa_score(auto, expert)
    
    # 一致性强度解释
    if kappa < 0:
        strength = "Poor"
    elif kappa < 0.20:
        strength = "Slight"
    elif kappa < 0.40:
        strength = "Fair"
    elif kappa < 0.60:
        strength = "Moderate"
    elif kappa < 0.80:
        strength = "Substantial"
    else:
        strength = "Almost perfect"
    
    print(f"\nCohen's Kappa = {kappa:.3f}")
    print(f"Agreement strength: {strength}")
    
    # 混淆矩阵
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(expert, auto)
    print("\nConfusion Matrix (Expert vs Auto):")
    print("                 Auto")
    print("             Fail    Pass")
    print(f"Expert Fail  {cm[0,0]:4d}    {cm[0,1]:4d}")
    print(f"       Pass  {cm[1,0]:4d}    {cm[1,1]:4d}")
    
    return kappa


# sklearn的cohen_kappa_score导入
try:
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
except ImportError:
    print("警告: scikit-learn未安装。Kappa分析将不可用。")
    print("请运行: pip install scikit-learn")
    
    def cohen_kappa_score(a, b):
        raise ImportError("需要安装scikit-learn")
    
    def confusion_matrix(a, b):
        raise ImportError("需要安装scikit-learn")


# ==================== 5. 辅助: 描述性统计汇总 ====================

def descriptive_summary(df):
    """生成各Mode的描述性统计"""
    print("\n" + "=" * 70)
    print("DESCRIPTIVE STATISTICS")
    print("=" * 70)
    
    summary = df.groupby('Level').agg(
        n=('decode_rate', 'count'),
        mean=('decode_rate', 'mean'),
        std=('decode_rate', 'std'),
        median=('decode_rate', 'median'),
        min=('decode_rate', 'min'),
        max=('decode_rate', 'max'),
        full_pass_rate=('full_pass', 'mean')
    ).reindex(['A', 'B', 'C', 'D', 'E'])
    
    print("\nDecoding Success Rate by Fragmentation Level:")
    print(summary.round(3).to_string())
    
    # Moov位置汇总
    print("\nDecoding Success Rate by Moov Placement:")
    moov_summary = df.groupby(['Level', 'moov'])['decode_rate'].median().unstack()
    print(moov_summary.round(3).to_string())
    
    return summary


# ==================== 6. 主程序 ====================

def main():
    # 文件路径（假设与脚本同目录）
    filepath = 'Test1.xlsx'
    
    if not os.path.exists(filepath):
        print(f"错误: 找不到文件 '{filepath}'")
        print("请将 Test1.xlsx 放在与此脚本相同的文件夹下，或修改 filepath 变量")
        return
    
    print("正在加载数据...")
    df = load_and_prepare_data(filepath)
    print(f"加载完成: {len(df)} 行数据")
    print(f"视频样本数: {df['sample_num'].nunique()}")
    print(f"配对数: {df['pair_id'].nunique()}")
    
    # 1. 描述性统计
    descriptive_summary(df)
    
    # 2. H3: Moov位置效应
    h3_results = test_moov_placement(df, metric='decode_rate')
    
    # 3. H1: 碎片化严重程度
    h1_stat, h1_p, h1_posthoc = test_fragmentation_severity(df, metric='decode_rate')
    
    # 4. H2: Kappa模板生成（可选）
    print("\n" + "=" * 70)
    print("生成Cohen's Kappa人工标注模板...")
    generate_kappa_template(df, output_path='expert_labels_template.csv', n_samples=36)
    
    # 汇总报告
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\n下一步:")
    print("1. 将上述统计结果填入论文 Chapter 4")
    print("2. 完成 expert_labels_template.csv 的人工标注后，运行 test_kappa()")
    print("3. 补充基线工具(Foremost/PhotoRec)数据后，进行方法比较检验")


if __name__ == '__main__':
    main()
