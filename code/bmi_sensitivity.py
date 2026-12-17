# -*- coding: utf-8 -*-
"""
BMI 敏感性分析：评估纳入 BMI 是否改善跨平台模型性能
设计：
  分析 A - NHANES 内部：7特征 vs 8特征(含BMI) 5折CV AUC 对比（BMI覆盖95%）
  分析 B - 以 NHANES(含BMI) 训练 → ELSA 有BMI子集 外部验证，比较 7 vs 8 特征
  分析 C - 主模型(CHARLS训练7特征)在三库有BMI子集上的性能一致性
输出：analysis/model_output/bmi_sensitivity.csv
"""
import os, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, auc, brier_score_loss

OUT = r'F:/Desktop/投稿中的论文/23-4公共数据库/analysis/model_output'
FEAT7 = ['age','sex','education','smoking','drinking','comorbidity','pain']
FEAT8 = FEAT7 + ['bmi']
RANDOM = 42
LABEL = 'depression'


def make_model():
    return Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(penalty='l1', solver='liblinear', C=0.1,
                                  max_iter=2000, random_state=RANDOM)),
    ])


def auc_of(y, p):
    f, t, _ = roc_curve(y, p)
    return auc(f, t)


def load():
    d = pd.read_csv(r'F:/Desktop/投稿中的论文/23-4公共数据库/analysis/analytic_combined_50plus.csv')
    for c in FEAT8 + [LABEL]:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    return d


def main():
    d = load()
    rows = []

    # ---------- 分析 A: NHANES 内部 ----------
    nh = d[(d.cohort == 'NHANES') & d[FEAT8 + [LABEL]].notna().all(axis=1)].copy()
    print(f'分析A - NHANES 有BMI完整病例: n={len(nh)}')
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    for tag, feats in [('7特征(无BMI)', FEAT7), ('8特征(含BMI)', FEAT8)]:
        X, y = nh[feats].values, nh[LABEL].values.astype(int)
        m = make_model()
        p = cross_val_predict(m, X, y, cv=cv, method='predict_proba')[:, 1]
        rows.append(dict(analysis='A_NHANES内部', cohort='NHANES', model=tag,
                         n=len(y), auc=auc_of(y, p), brier=brier_score_loss(y, p)))

    # ---------- 分析 B: NHANES 训练 → ELSA 有BMI子集 外部验证 ----------
    el = d[(d.cohort == 'ELSA') & d[FEAT8 + [LABEL]].notna().all(axis=1)].copy()
    print(f'分析B - ELSA 有BMI完整病例: n={len(el)}')
    for tag, feats in [('7特征(无BMI)', FEAT7), ('8特征(含BMI)', FEAT8)]:
        Xtr, ytr = nh[feats].values, nh[LABEL].values.astype(int)
        m = make_model().fit(Xtr, ytr)
        Xex, yex = el[feats].values, el[LABEL].values.astype(int)
        p = m.predict_proba(Xex)[:, 1]
        rows.append(dict(analysis='B_NHANES训练_ELSA外部', cohort='ELSA', model=tag,
                         n=len(yex), auc=auc_of(yex, p), brier=brier_score_loss(yex, p)))

    # ---------- 分析 C: 主模型(CHARLS训练7特征)在三库有BMI子集 ----------
    ch = d[(d.cohort == 'CHARLS') & d[FEAT7 + [LABEL]].notna().all(axis=1)].copy()
    m7 = make_model().fit(ch[FEAT7].values, ch[LABEL].values.astype(int))
    for name, sub in [('NHANES', nh), ('ELSA', el)]:
        p = m7.predict_proba(sub[FEAT7].values)[:, 1]
        y = sub[LABEL].values.astype(int)
        rows.append(dict(analysis='C_主模型有BMI子集', cohort=name, model='7特征(无BMI,CHARLS训练)',
                         n=len(y), auc=auc_of(y, p), brier=brier_score_loss(y, p)))

    res = pd.DataFrame(rows).round(4)
    p = OUT + '/bmi_sensitivity.csv'
    res.to_csv(p, index=False, encoding='utf-8-sig')
    print('\n=== BMI 敏感性分析结果 ===')
    print(res.to_string(index=False))
    print(f'\n结果已保存: {p}')

    # 关键结论
    a7 = res[(res.analysis == 'A_NHANES内部') & (res.model == '7特征(无BMI)')].auc.values[0]
    a8 = res[(res.analysis == 'A_NHANES内部') & (res.model == '8特征(含BMI)')].auc.values[0]
    b7 = res[(res.analysis == 'B_NHANES训练_ELSA外部') & (res.model == '7特征(无BMI)')].auc.values[0]
    b8 = res[(res.analysis == 'B_NHANES训练_ELSA外部') & (res.model == '8特征(含BMI)')].auc.values[0]
    print(f'\nNHANES内部 AUC：7特征 {a7:.3f} → 8特征 {a8:.3f} (Δ={a8-a7:+.3f})')
    print(f'ELSA外部 AUC：7特征 {b7:.3f} → 8特征 {b8:.3f} (Δ={b8-b7:+.3f})')


if __name__ == '__main__':
    main()
