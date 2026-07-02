# -*- coding: utf-8 -*-

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
import warnings
import os
import glob
import time

warnings.filterwarnings('ignore')
start_time = time.time()


SAMPLE_USERS = 1000          # 采样用户数（可改为500）
PREDICT_DATE = '2014-12-18'
SUBMIT_TOP_K = 5

# 自动查找数据文件
user_files = glob.glob('*train_user*.csv')
if user_files:
    USER_DATA_PATH = user_files[0]
else:
    raise FileNotFoundError("未找到用户行为数据文件")
item_files = glob.glob('*train_item*.csv')
if item_files:
    ITEM_DATA_PATH = item_files[0]
else:
    raise FileNotFoundError("未找到商品子集数据文件")

print(f"用户数据: {USER_DATA_PATH}")
print(f"商品数据: {ITEM_DATA_PATH}")

# =加载数据（采样用户）
print("加载数据（仅读取必要列，采样用户）...")

# 先读取全部 user_id，再随机选择
user_ids = pd.read_csv(USER_DATA_PATH, usecols=['user_id'])['user_id'].unique()
print(f"总用户数: {len(user_ids)}")
if len(user_ids) > SAMPLE_USERS:
    chosen_users = np.random.choice(user_ids, size=SAMPLE_USERS, replace=False)
else:
    chosen_users = user_ids

# 分块读取行为数据，只保留采样用户（避免一次性加载全部）
chunk_size = 50000
user_data_list = []
for chunk in pd.read_csv(USER_DATA_PATH, chunksize=chunk_size):
    chunk = chunk[chunk['user_id'].isin(chosen_users)]
    if not chunk.empty:
        user_data_list.append(chunk)
user_data = pd.concat(user_data_list, ignore_index=True)
del user_data_list

# 读取商品子集
item_data = pd.read_csv(ITEM_DATA_PATH)

# 时间处理
user_data['time'] = pd.to_datetime(user_data['time'])
user_data['date'] = user_data['time'].dt.date
user_data['hour'] = user_data['time'].dt.hour

print(f"采样后行为数据量: {len(user_data)}")
print(f"商品子集P大小: {len(item_data)}")


train_hist = user_data[user_data['date'] < pd.to_datetime(PREDICT_DATE).date()]
val_data = user_data[user_data['date'] == pd.to_datetime(PREDICT_DATE).date()]

print(f"训练数据: {len(train_hist)}, 验证数据: {len(val_data)}")

# 验证集正样本
val_positive = val_data[val_data['behavior_type'] == 4][['user_id', 'item_id']].drop_duplicates()
val_positive['label'] = 1
print(f"验证集正样本数: {len(val_positive)}")

# 如果验证集正样本太少，改用全部历史数据构造（将最后一天作为验证）
if len(val_positive) < 10:
    print("验证集正样本太少，改用时间切分：取最后一天为验证")
    # 将训练历史中最后一天作为验证日
    last_date = train_hist['date'].max()
    val_data = train_hist[train_hist['date'] == last_date]
    train_hist = train_hist[train_hist['date'] < last_date]
    val_positive = val_data[val_data['behavior_type'] == 4][['user_id', 'item_id']].drop_duplicates()
    val_positive['label'] = 1
    print(f"新验证集正样本数: {len(val_positive)}")


print("构建极简特征...")

# 核心特征：用户-商品交互统计
cross_feats = train_hist.groupby(['user_id', 'item_id']).agg(
    inter_cnt=('behavior_type', 'count'),
    buy_cnt=('behavior_type', lambda x: (x == 4).sum())
).reset_index()

# 用户整体统计
user_stats = train_hist.groupby('user_id').agg(
    user_total=('behavior_type', 'count'),
    user_buys=('behavior_type', lambda x: (x == 4).sum())
).reset_index()

# 商品整体统计
item_stats = train_hist.groupby('item_id').agg(
    item_total=('behavior_type', 'count'),
    item_buys=('behavior_type', lambda x: (x == 4).sum())
).reset_index()
# 加上商品类别（从item_data取）
item_stats = item_stats.merge(item_data[['item_id','item_category']], on='item_id', how='left')
item_stats['item_category'] = item_stats['item_category'].fillna(-1)

# 构建候选集：验证集中的user-item对（或随机负采样）
if len(val_data) > 0:
    cand_pairs = val_data[['user_id','item_id']].drop_duplicates()
else:
    # 若验证集为空，则从训练集中随机选负样本（演示用）
    all_items = item_data['item_id'].unique()
    users = train_hist['user_id'].unique()
    cand_list = []
    for u in users[:200]:
        bought = train_hist[(train_hist['user_id']==u) & (train_hist['behavior_type']==4)]['item_id'].unique()
        candidates = np.random.choice(all_items, size=min(20, len(all_items)), replace=False)
        for it in candidates:
            if it not in bought:
                cand_list.append([u, it])
    cand_pairs = pd.DataFrame(cand_list, columns=['user_id','item_id']).drop_duplicates()

print(f"候选对数量: {len(cand_pairs)}")

# 合并特征
feature_df = cand_pairs.merge(cross_feats, on=['user_id','item_id'], how='left').fillna(0)
feature_df = feature_df.merge(user_stats, on='user_id', how='left').fillna(0)
feature_df = feature_df.merge(item_stats, on='item_id', how='left').fillna(0)

# 标签
feature_df = feature_df.merge(val_positive, on=['user_id','item_id'], how='left')
feature_df['label'] = feature_df['label'].fillna(0)

# 准备特征矩阵
X = feature_df.drop(['user_id','item_id','label'], axis=1)
y = feature_df['label']

# 处理类别
if 'item_category' in X.columns:
    X['item_category'] = X['item_category'].astype('int32')

# 划分训练验证
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
print(f"训练样本: {len(X_train)}, 验证样本: {len(X_val)}")


print("训练逻辑回归模型...")
model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# 预测
y_pred_prob = model.predict_proba(X_val)[:, 1]
y_pred_binary = (y_pred_prob >= 0.5).astype(int)

precision, recall, f1, _ = precision_recall_fscore_support(y_val, y_pred_binary, average='binary')
print(f"\n===== 验证结果 =====")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")


print("生成提交文件...")
# 用所有用户的历史商品+热门商品补足
all_users = feature_df['user_id'].unique()
# 获取热门商品（从训练数据中统计）
hot_items = item_stats.sort_values('item_total', ascending=False)['item_id'].head(50).tolist()

sub_pairs = []
for user in all_users[:300]:  # 只生成前300用户，避免文件过大
    hist_items = train_hist[train_hist['user_id']==user]['item_id'].unique()
    candidates = set(hist_items)
    if len(candidates) < SUBMIT_TOP_K:
        candidates.update(hot_items[:SUBMIT_TOP_K - len(candidates)])
    # 只保留在商品子集P中的商品
    candidates = candidates & set(item_data['item_id'].unique())
    for it in list(candidates)[:SUBMIT_TOP_K]:
        sub_pairs.append([user, it])

sub_df = pd.DataFrame(sub_pairs, columns=['user_id','item_id']).drop_duplicates()
sub_df.to_csv('tianchi_mobile_recommendation_predict.csv', index=False, encoding='utf-8')
print(f"提交文件生成，共 {len(sub_df)} 条记录")
print("样例：")
print(sub_df.head(10))

# 特征重要性（逻辑回归系数）
print("\n特征重要性（系数绝对值）:")
feat_imp = pd.DataFrame({
    'feature': X.columns,
    'coef': model.coef_[0]
})
feat_imp['abs_coef'] = feat_imp['coef'].abs()
feat_imp = feat_imp.sort_values('abs_coef', ascending=False).head(10)
print(feat_imp[['feature','coef']])

print(f"\n总耗时: {time.time()-start_time:.2f} 秒")
print("===== 全部完成 =====")