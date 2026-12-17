# -*- coding: utf-8 -*-
"""
三库清洗与变量合成：NHANES 2009-2010 / CHARLS 2011 / ELSA Wave1
产出统一 schema 的分析数据集，供跨平台抑郁预测模型使用。

统一 schema:
  id, cohort, age, sex(1=男,0=女), education(1=高中及以上), bmi,
  smoking(0/1), drinking(0/1), comorbidity(0/1), pain(0/1),
  depression_score, depression(0/1)

量表与关键编码处理：
- NHANES PHQ-9 DPQ010-090: 0-3；XPT 的 0 读成 5.4e-79 需修正；
  7(拒答)/9(不知) → 缺失；>=10 阳性。
- CHARLS CES-D-10 dc009-018: 1-4；dc013/dc016 为正向题反向(5-x)；
  转 0-3 后总分 0-30，>=10 阳性。
- ELSA CES-D-8 psceda-h: 实测为 1/2 二值编码（1=否,2=是），非 1-4；
  pscedd/pscedf 为正向题（happy/enjoyed life）需反向：2→否,1→是；
  负值(-9/-8/-1)特殊码→缺失；转 0/1 后总分 0-8，>=3 阳性（文献常用切点）。
"""
import os, zipfile, tempfile
import pandas as pd
import numpy as np
import pyreadstat

ROOT = r'F:/Desktop/投稿中的论文/23-4公共数据库'
OUT = ROOT + '/analysis'
os.makedirs(OUT, exist_ok=True)
SAS_ZERO = 5.397605346934028e-79

def clean_sas_zero(df):
    """NHANES XPT: 5.4e-79 实际是 0"""
    return df.mask(df.abs() < 1e-70, 0.0)

def phq_score(dpq):
    cols = [f'DPQ{i:03d}' for i in range(10, 100, 10)]
    x = clean_sas_zero(dpq[cols].astype(float))
    x = x.mask(x.isin([7, 9]))
    return x.sum(axis=1, min_count=1)

def cesd_score(df, cols, reverse):
    x = df[cols].astype(float).copy()
    x = x.mask(~x.isin([1, 2, 3, 4]))       # 特殊码→缺失
    for c in reverse:
        x[c] = 5 - x[c]                      # 正向题反向
    x = x - 1                                # 1-4 → 0-3
    return x.sum(axis=1, min_count=1)

# ==================== NHANES ====================
def build_nhanes():
    print('\n===== NHANES 2009-2010 =====')
    B = ROOT + '/rawdata/NHANES/2009-2010/'
    rd = lambda f: pd.read_sas(B + f, format='xport')

    demo = rd('DEMO_F.xpt')
    race_col = 'DMARETHN' if 'DMARETHN' in demo.columns else ('DMARACER' if 'DMARACER' in demo.columns else 'RIDRETH1')
    df = demo[['SEQN', 'RIDAGEYR', 'RIAGENDR', 'DMDEDUC2', race_col, 'INDFMPIR', 'DMDMARTL']].copy()
    df = df[(df['RIDAGEYR'] >= 20) & (df['RIDAGEYR'] <= 85)].copy()
    df['age'] = df['RIDAGEYR']
    df['sex'] = np.where(df['RIAGENDR'] == 1, 1, 0)
    df['education'] = np.where(df['DMDEDUC2'].isin([3, 4, 5]), 1, 0)

    # PHQ-9
    dpq = rd('DPQ_F.xpt')
    df['depression_score'] = phq_score(dpq).reindex(df.index)
    dpq_idx = dpq.set_index('SEQN')
    s = phq_score(dpq_idx)
    df = df.set_index('SEQN')
    df['depression_score'] = s.reindex(df.index).values
    df = df.reset_index()
    df['depression'] = (df['depression_score'] >= 10).astype('Int64')

    # 疼痛 ARQ010 或 ARQ024A-G 任一=1
    arq = rd('ARQ_F.xpt').set_index('SEQN')
    pcols = ['ARQ010'] + [f'ARQ024{c}' for c in 'ABCDEFG']
    pp = arq[pcols].eq(1).any(axis=1).astype(int)
    df = df.set_index('SEQN')
    df['pain'] = pp.reindex(df.index).fillna(0).astype(int)
    df = df.reset_index()

    # BMI
    bmi = rd('BMX_F.xpt')[['SEQN', 'BMXBMI']].rename(columns={'BMXBMI': 'bmi'})
    df = df.merge(bmi, on='SEQN', how='left')

    # 吸烟 SMQ020(ever 100 cigs)=1；饮酒 ALQ101(>=12 drinks/yr)=1
    smq = rd('SMQ_F.xpt')[['SEQN', 'SMQ020']].copy()
    smq['smoking'] = np.where(smq['SMQ020'] == 1, 1, 0)
    alq = rd('ALQ_F.xpt')[['SEQN', 'ALQ101']].copy()
    alq['drinking'] = np.where(alq['ALQ101'] == 1, 1, 0)
    df = df.merge(smq[['SEQN', 'smoking']], on='SEQN', how='left')
    df = df.merge(alq[['SEQN', 'drinking']], on='SEQN', how='left')

    # 共病：MCQ160B-M 任一=1（7/9→缺失）
    mcq = rd('MCQ_F.xpt')
    ccols = [f'MCQ160{c}' for c in list('BCDEFGIKLMN') if f'MCQ160{c}' in mcq.columns]
    cx = mcq[ccols].mask(mcq[ccols].isin([7, 9]))
    mcq['comorbidity'] = cx.eq(1).any(axis=1).astype(int)
    df = df.merge(mcq[['SEQN', 'comorbidity']], on='SEQN', how='left')

    df['cohort'] = 'NHANES'
    df['id'] = df['SEQN'].astype(str)
    keep = ['id','cohort','age','sex','education','bmi','smoking','drinking','comorbidity',
            'pain','depression_score','depression']
    out = df[keep].dropna(subset=['depression']).copy()
    out['depression'] = out['depression'].astype(int)
    return out

# ==================== CHARLS 2011 ====================
def build_charls():
    print('\n===== CHARLS 2011 =====')
    B = ROOT + '/rawdata/CHARLS/'
    health = pd.read_stata(B + '2011/health_status_and_functioning.dta', convert_categoricals=False)
    demo = pd.read_stata(B + '2011/demographic_background.dta', convert_categoricals=False)

    df = health[['ID'] + [f'dc{i:03d}' for i in range(9, 19)]].copy()
    df['depression_score'] = cesd_score(df, [f'dc{i:03d}' for i in range(9,19)], ['dc013','dc016'])
    df['depression'] = (df['depression_score'] >= 10).astype('Int64')

    # 疼痛 da041=1 有疼痛；da042s* 为部位选择（记录但以 da041 为主定义）
    pain = health[['ID', 'da041']].copy()
    pain['pain'] = np.where(pain['da041'] == 1, 1, 0)
    df = df.merge(pain[['ID','pain']], on='ID', how='left')

    # 人口学：性别 rgender(1=男,2=女)，教育 bd001，年龄由出生年算
    d = demo[['ID', 'ba002_1', 'rgender', 'bd001']].copy()
    d['age'] = 2011 - d['ba002_1']
    d['sex'] = np.where(d['rgender'] == 1, 1, 0)
    d['education'] = np.where(d['bd001'].isin([3,4,5,6,7,8]), 1, 0)  # 高中及以上
    df = df.merge(d[['ID','age','sex','education']], on='ID', how='left')

    # BMI: biomarkers 身高 qi002 / 体重 ql002 (cm, kg)
    bio = pd.read_stata(B + '2011/biomarkers.dta', convert_categoricals=False)
    # qi002 身高单位为米(1.44-1.99)，ql002 体重 kg；异常值(身高>2.5或<1)剔除
    bio_valid = bio[(bio['qi002'].between(1, 2.5)) & (bio['ql002'].between(20, 200))].copy()
    bio_valid['bmi'] = bio_valid['ql002'] / (bio_valid['qi002'])**2
    df = df.merge(bio_valid[['ID','bmi']], on='ID', how='left')

    # 行为/共病：基于 ID 合并，避免 merge 后索引错位
    beh = health[['ID']].copy()
    # 吸烟 da059(Smoke or Not) 1=是,2=否
    beh['smoking'] = np.where(beh.index.map(health['da059']) == 1, 1, 0)
    # 饮酒 da068s1-3 任一非空(喝过白酒/啤酒/红酒)
    beh['drinking'] = health[['da068s1','da068s2','da068s3']].notna().any(axis=1).astype(int)
    # 共病 da007_1_ ~ da007_14_ 任一=1(1=有,2=无)
    ccols = [f'da007_{i}_' for i in range(1,15)]
    beh['comorbidity'] = health[ccols].eq(1).any(axis=1).astype(int)
    df = df.merge(beh[['ID','smoking','drinking','comorbidity']], on='ID', how='left')
    df['cohort'] = 'CHARLS'
    df['id'] = df['ID'].astype(str)
    keep = ['id','cohort','age','sex','education','bmi','smoking','drinking','comorbidity',
            'pain','depression_score','depression']
    out = df[keep].dropna(subset=['depression']).copy()
    out['depression'] = out['depression'].astype(int)
    return out

# ==================== ELSA Wave1 ====================
def build_elsa():
    print('\n===== ELSA Wave1 =====')
    z = zipfile.ZipFile(ROOT + '/rawdata/ELSA/5050spss_D06B105AB1B6A9CC6C86DBAEB8CB078DA3CDE74E6092F1BAEE2EA94FCC895B58_V1.zip')
    w1name = [n for n in z.namelist() if n.endswith('wave_1_core_data_v3.sav')][0]
    tmp_w1 = os.path.join(tempfile.gettempdir(), 'elsa_w1_core.sav')
    with open(tmp_w1, 'wb') as f:
        f.write(z.read(w1name))
    core, meta = pyreadstat.read_sav(tmp_w1)
    cesd_cols = [f'psced{c}' for c in 'abcdefgh']
    # ELSA W1-5 原始编码：1=是(Yes), 2=否(No)
    # 负向题(psceda/b/c/e/g/h): 1=有症状→1分, 2=无→0分
    # 正向题(pscedd=happy, pscedf=enjoyed life): 1=否→1分(抑郁), 2=是→0分
    x = core[cesd_cols].astype(float).copy()
    x = x.mask(x < 0)                              # -9/-8/-1 特殊码→缺失
    bin_score = (x == 1).astype(float).where(x.notna())  # 1→1分
    bin_score['pscedd'] = (x['pscedd'] == 2).astype(float).where(x['pscedd'].notna())
    bin_score['pscedf'] = (x['pscedf'] == 2).astype(float).where(x['pscedf'].notna())
    core['depression_score'] = bin_score.sum(axis=1, min_count=1)  # 0-8
    core['depression'] = (core['depression_score'] >= 3).astype('Int64')
    core['pain'] = np.where(core['hepain'] == 1, 1, 0)

    # 人口学：core 的 indsex(1=男,2=女)、edqual(教育)；
    # 年龄用 Harmonized 的 r1agey，按 idauniq 合并
    hname = [n for n in z.namelist() if n.endswith('gh_elsa_h.sav')][0]
    tmp_h = os.path.join(tempfile.gettempdir(), 'gh_elsa_h.sav')
    with open(tmp_h, 'wb') as f:
        f.write(z.read(hname))
    harm, hmeta = pyreadstat.read_sav(tmp_h, usecols=['idauniq','r1agey','r2mbmi'])
    harm = harm.set_index('idauniq')
    age_map = harm['r1agey']
    bmi_map = harm['r2mbmi']

    # 行为/共病（Wave1 core）：
    # 吸烟 hesmk 1=曾吸烟,2=从未；负值(-9/-8/-1)→0
    smoking = (core['hesmk'] == 1).astype(int).where(core['hesmk'] > 0)
    # 饮酒 heala 1-5=过去12月饮过(频率),6=不饮；负值→缺失
    drinking = core['heala'].between(1,5).astype(int).where(core['heala'] > 0)
    # 共病 heill 1=有长期疾病,2=无
    comorbidity = (core['heill'] == 1).astype(int).where(core['heill'] > 0)

    out = pd.DataFrame({
        'id': core['idauniq'].astype(str),
        'cohort': 'ELSA',
        'age': core['idauniq'].map(age_map).values,
        'sex': np.where(core['indsex'] == 1, 1, 0),
        'education': np.where(core['edqual'].isin([3,4,5,6,7]), 1, 0),
        'bmi': core['idauniq'].map(bmi_map).values,
        'smoking': smoking.values,
        'drinking': drinking.values,
        'comorbidity': comorbidity.values,
        'pain': core['pain'],
        'depression_score': core['depression_score'],
        'depression': core['depression'],
    })
    out = out.dropna(subset=['depression']).copy()
    out['depression'] = out['depression'].astype(int)
    return out

if __name__ == '__main__':
    datasets = {}
    try:
        datasets['NHANES'] = build_nhanes()
    except Exception as e:
        print('NHANES FAILED:', repr(e))
    try:
        datasets['CHARLS'] = build_charls()
    except Exception as e:
        print('CHARLS FAILED:', repr(e))
    try:
        datasets['ELSA'] = build_elsa()
    except Exception as e:
        print('ELSA FAILED:', repr(e))

    frames = []
    for k, v in datasets.items():
        p = OUT + f'/analytic_{k.lower()}.csv'
        v.to_csv(p, index=False, encoding='utf-8-sig')
        print(f'\n--- {k}: {len(v)} rows → {p}')
        print('  抑郁阳性:', int(v['depression'].sum()), f"({v['depression'].mean()*100:.1f}%)")
        print('  疼痛阳性:', int(v['pain'].sum()), f"({v['pain'].mean()*100:.1f}%)")
        print('  平均分:', round(v['depression_score'].mean(), 2))
        print('  年龄均值:', round(v['age'].mean(), 1), '| BMI均值:', round(v['bmi'].mean(), 1))
        # 跨队列对齐版：50-85岁，核心协变量完整
        aligned = v[(v['age'] >= 50) & (v['age'] <= 85)].copy()
        frames.append(aligned)

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        cp = OUT + '/analytic_combined_50plus.csv'
        combined.to_csv(cp, index=False, encoding='utf-8-sig')
        print(f'\n===== 合并数据集(50-85岁): {len(combined)} 行 → {cp}')
        print(combined.groupby('cohort').agg(n=('id','size'), age=('age','mean'),
              dep_rate=('depression','mean'), pain_rate=('pain','mean')).round(3).to_string())
