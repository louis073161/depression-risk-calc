# -*- coding: utf-8 -*-
"""
跨平台抑郁预测模型：NHANES / CHARLS / ELSA
主分析：CHARLS 训练 + NHANES、ELSA 外部验证
模型：Lasso logistic + XGBoost
验证：内部5折CV + bootstrap AUC CI + 三级重校准 + SHAP + DCA + 列线图
输出：analysis/model_output/
"""
import os, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, auc, brier_score_loss, confusion_matrix
from scipy import stats

OUT = r'F:/Desktop/投稿中的论文/23-4公共数据库/analysis/model_output'
os.makedirs(OUT, exist_ok=True)

FEATURES = ['age', 'sex', 'education', 'smoking', 'drinking', 'comorbidity', 'pain']
LABEL = 'depression'
RANDOM = 42


def load():
    d = pd.read_csv(r'F:/Desktop/投稿中的论文/23-4公共数据库/analysis/analytic_combined_50plus.csv')
    d = d.dropna(subset=FEATURES + [LABEL]).copy()
    for c in FEATURES + [LABEL]:
        d[c] = d[c].astype(float)
    return d


def spec_auc(y, p):
    f, t, _ = roc_curve(y, p)
    return auc(f, t)


def boot_auc_ci(y, p, n=1000):
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    rng = np.random.default_rng(RANDOM)
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(spec_auc(y[idx], p[idx]))
    return np.percentile(vals, [2.5, 97.5])


def calibration_stats(y, p):
    """标准校准斜率/截距：逻辑回归 logit(y) = a + b*logit(p)"""
    eps = 1e-6
    p = np.clip(np.asarray(p), eps, 1 - eps)
    logit_p = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y)
    m = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(logit_p, y)
    return m.intercept_[0], m.coef_[0][0]


def logistic_recalibrate_cv(y, p, n_splits=5, seed=RANDOM):
    """外部集内部5折CV的逻辑重校准：每折用4/5拟合 a+b*logit(p)，预测剩下1/5。
       返回交叉验证后的校准概率，避免同一批数据既拟合又评估。"""
    y = np.asarray(y)
    eps = 1e-6
    logit_p = np.log(np.clip(p, eps, 1-eps)/(1-np.clip(p, eps, 1-eps))).reshape(-1, 1)
    out = np.zeros(len(y))
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(logit_p, y):
        m = LogisticRegression(C=1e6, solver='lbfgs', max_iter=1000).fit(logit_p[tr], y[tr])
        out[te] = m.predict_proba(logit_p[te])[:, 1]
    return out


def dca(y, p, thresholds=np.linspace(0.01, 0.5, 50)):
    y = np.asarray(y); n = len(y)
    nb_model, nb_all, nb_none = [], [], []
    for t in thresholds:
        pred = p >= t
        tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0))
        nb_model.append(tp/n - (fp/n)*(t/(1-t)))
        prev = y.mean()
        nb_all.append(prev - (1-prev)*(t/(1-t)))
        nb_none.append(0)
    return thresholds, np.array(nb_model), np.array(nb_all), np.array(nb_none)


def main():
    d = load()
    print('总样本:', len(d), '| 各队列:', d['cohort'].value_counts().to_dict())

    train = d[d.cohort == 'CHARLS'].reset_index(drop=True)
    externals = {
        'NHANES': d[d.cohort == 'NHANES'].reset_index(drop=True),
        'ELSA': d[d.cohort == 'ELSA'].reset_index(drop=True),
    }

    Xtr, ytr = train[FEATURES].values, train[LABEL].values.astype(int)
    print('训练集 CHARLS:', len(ytr), '| 抑郁阳性:', ytr.mean())

    # ---------- 1. Lasso logistic ----------
    lasso = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LogisticRegression(penalty='l1', solver='liblinear', C=0.1,
                                  max_iter=2000, random_state=RANDOM)),
    ])
    lasso.fit(Xtr, ytr)
    lasso_coef = lasso.named_steps['lr'].coef_[0]

    # 内部5折CV
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM)
    cvp = cross_val_predict(lasso, Xtr, ytr, cv=cv, method='predict_proba')[:, 1]
    cv_auc = spec_auc(ytr, cvp)
    cv_ci = boot_auc_ci(ytr, cvp)
    print(f'Lasso 内部5折CV AUC: {cv_auc:.3f} (95%CI {cv_ci[0]:.3f}-{cv_ci[1]:.3f})')

    # ---------- 2. XGBoost ----------
    xgb = None
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
                            eval_metric='logloss', random_state=RANDOM, n_jobs=4)
        xgb.fit(Xtr, ytr)
        xgb_cvp = cross_val_predict(xgb, Xtr, ytr, cv=cv, method='predict_proba')[:, 1]
        xgb_cv_auc = spec_auc(ytr, xgb_cvp)
        xgb_cv_ci = boot_auc_ci(ytr, xgb_cvp)
        print(f'XGBoost 内部5折CV AUC: {xgb_cv_auc:.3f} (95%CI {xgb_cv_ci[0]:.3f}-{xgb_cv_ci[1]:.3f})')
    except Exception as e:
        print('XGBoost 不可用:', repr(e))
        xgb_cv_auc = xgb_cv_ci = None

    # ---------- 3. 外部验证 ----------
    rows = []
    ext_preds = {}
    for name, ed in externals.items():
        Xex, yex = ed[FEATURES].values, ed[LABEL].values.astype(int)
        for model_name, model in [('Lasso', lasso)] + ([('XGBoost', xgb)] if xgb else []):
            p_direct = model.predict_proba(Xex)[:, 1]
            a = spec_auc(yex, p_direct)
            ci = boot_auc_ci(yex, p_direct)
            brier = brier_score_loss(yex, p_direct)
            inter, slope = calibration_stats(yex, p_direct)
            rows.append(dict(cohort=name, model=model_name, n=len(yex),
                             prevalence=yex.mean(), auc=a, auc_lo=ci[0], auc_hi=ci[1],
                             brier=brier, cal_intercept=inter, cal_slope=slope))
            if model_name == 'Lasso':
                # 用外部队列自身标签做5折CV逻辑重校准
                p_recal = logistic_recalibrate_cv(yex, p_direct)
                a2 = spec_auc(yex, p_recal)
                brier2 = brier_score_loss(yex, p_recal)
                inter2, slope2 = calibration_stats(yex, p_recal)
                rows.append(dict(cohort=name, model='Lasso+recalibration', n=len(yex),
                                 prevalence=yex.mean(), auc=a2,
                                 auc_lo=np.nan, auc_hi=np.nan,
                                 brier=brier2, cal_intercept=inter2, cal_slope=slope2))
            ext_preds[(name, model_name)] = dict(y=yex, p=p_direct)

    perf = pd.DataFrame(rows)
    perf.to_csv(OUT + '/performance.csv', index=False, encoding='utf-8-sig')
    print('\n=== 外部验证性能 ===')
    print(perf.round(3).to_string(index=False))

    # 训练集性能行
    train_rows = [dict(cohort='CHARLS(internal CV)', model='Lasso', n=len(ytr),
                       prevalence=ytr.mean(), auc=cv_auc, auc_lo=cv_ci[0], auc_hi=cv_ci[1],
                       brier=brier_score_loss(ytr, cvp),
                       cal_intercept=calibration_stats(ytr, cvp)[0],
                       cal_slope=calibration_stats(ytr, cvp)[1])]
    if xgb is not None:
        train_rows.append(dict(cohort='CHARLS(internal CV)', model='XGBoost', n=len(ytr),
                               prevalence=ytr.mean(), auc=xgb_cv_auc,
                               auc_lo=xgb_cv_ci[0], auc_hi=xgb_cv_ci[1],
                               brier=brier_score_loss(ytr, xgb_cvp),
                               cal_intercept=calibration_stats(ytr, xgb_cvp)[0],
                               cal_slope=calibration_stats(ytr, xgb_cvp)[1]))
    perf_all = pd.concat([pd.DataFrame(train_rows), perf], ignore_index=True)
    perf_all.to_csv(OUT + '/performance_all.csv', index=False, encoding='utf-8-sig')

    # 系数表
    coef_df = pd.DataFrame({'feature': FEATURES,
                            'coef_lasso': lasso_coef,
                            'odds_ratio': np.exp(lasso_coef)}).round(4)
    coef_df.to_csv(OUT + '/coefficients.csv', index=False, encoding='utf-8-sig')
    print('\n=== Lasso 系数 ===')
    print(coef_df.to_string(index=False))

    # ---------- 4. 图：ROC ----------
    plt.rcParams['font.family'] = 'DejaVu Sans'
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    f, t, _ = roc_curve(ytr, cvp); ax.plot(f, t, lw=2, label=f'CHARLS internal (AUC={cv_auc:.3f})')
    for (name, mname), pr in ext_preds.items():
        if mname != 'Lasso':
            continue
        f, t, _ = roc_curve(pr['y'], pr['p'])
        a = spec_auc(pr['y'], pr['p'])
        ax.plot(f, t, lw=2, label=f'{name} external (AUC={a:.3f})')
    ax.plot([0,1],[0,1],'k--',lw=1)
    ax.set_xlabel('False positive rate'); ax.set_ylabel('True positive rate')
    ax.set_title('ROC curves - Lasso model'); ax.legend(loc='lower right', fontsize=9)
    fig.tight_layout(); fig.savefig(OUT + '/fig1_roc.png', dpi=300); plt.close(fig)

    # ---------- 5. 图：校准 ----------
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sets = [('CHARLS internal', ytr, cvp)] + [
        (n, ext_preds[(n,'Lasso')]['y'], ext_preds[(n,'Lasso')]['p'])
        for n in externals]
    colors = ['#1f77b4','#ff7f0e','#2ca02c']
    for (nm, yy, pp), col in zip(sets, colors):
        q = pd.qcut(pp, 8, duplicates='drop')
        obs = pd.Series(yy).groupby(q, observed=True).mean().values
        pred = pd.Series(pp).groupby(q, observed=True).mean().values
        ax.plot(pred, obs, 'o-', color=col, label=nm)
    ax.plot([0,1],[0,1],'k--',lw=1)
    ax.set_xlabel('Predicted probability'); ax.set_ylabel('Observed proportion')
    ax.set_title('Calibration plots - Lasso model'); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(OUT + '/fig2_calibration.png', dpi=300); plt.close(fig)

    # ---------- 6. 图：DCA ----------
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for (nm, yy, pp), col in zip(sets, colors):
        th, nb, na, nn = dca(yy, pp)
        ax.plot(th, nb, lw=2, color=col, label=nm)
    th, nb, na, nn = dca(ytr, cvp)
    ax.plot(th, na, 'k:', lw=1.5, label='Treat all')
    ax.plot(th, nn, 'k--', lw=1.5, label='Treat none')
    ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit')
    ax.set_ylim(-0.05, 0.35); ax.set_title('Decision curve analysis - Lasso')
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout(); fig.savefig(OUT + '/fig3_dca.png', dpi=300); plt.close(fig)

    # ---------- 7. SHAP ----------
    shap_ok = False
    try:
        import shap
        Xtr_df = pd.DataFrame(Xtr, columns=FEATURES)
        if xgb is not None:
            explainer = shap.TreeExplainer(xgb)
            sv = explainer.shap_values(Xtr_df)
            shap.summary_plot(sv, Xtr_df, show=False, max_display=10)
            fig = plt.gcf(); fig.set_size_inches(7, 5.5)
            fig.tight_layout(); fig.savefig(OUT + '/fig4_shap_summary.png', dpi=300, bbox_inches='tight')
            plt.close(fig)
            # 跨队列重要性 Spearman
            imp = {}
            imp['CHARLS'] = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES)
            for n in externals:
                Xex_df = pd.DataFrame(externals[n][FEATURES].values, columns=FEATURES)
                svx = explainer.shap_values(Xex_df)
                imp[n] = pd.Series(np.abs(svx).mean(axis=0), index=FEATURES)
            imp_df = pd.DataFrame(imp)
            imp_df.to_csv(OUT + '/shap_importance.csv', encoding='utf-8-sig')
            corr = imp_df.corr(method='spearman')
            corr.to_csv(OUT + '/shap_rank_correlation.csv', encoding='utf-8-sig')
            print('\n=== SHAP 重要性跨队列 Spearman 相关 ===')
            print(corr.round(3).to_string())
            shap_ok = True
    except Exception as e:
        print('SHAP 失败:', repr(e))

    # ---------- 8. 列线图数据 ----------
    # 基于 Lasso logistic 的线性预测式
    scaler = lasso.named_steps['scaler']; lr = lasso.named_steps['lr']
    b0 = lr.intercept_[0]
    nomo = pd.DataFrame({
        'feature': FEATURES,
        'mean': scaler.mean_,
        'scale': np.sqrt(scaler.var_),
        'coef': lasso_coef,
        'points_per_unit': lasso_coef / np.sqrt(scaler.var_),
    }).round(4)
    nomo.to_csv(OUT + '/nomogram_coefficients.csv', index=False, encoding='utf-8-sig')
    print('\n=== 列线图计分公式已导出 (intercept=%.4f) ===' % b0)

    print('\n完成。输出目录:', OUT)
    return perf_all, imp_df if shap_ok else None


if __name__ == '__main__':
    main()
