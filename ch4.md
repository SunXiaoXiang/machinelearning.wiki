# 4.1 基本流程
基于树的结构来进行决策的，基本流程是“分而治之”（divide-and-conquer）策略。最终目的，样本越分越纯

# 4.2 划分选择
## 4.2.1 信息增益（information gain)
“信息熵”（information entropy）是度量样本集合纯度最常见的一种指标。
$$Ent(D)=-\sum_{k=1}^{|y|}p_klog_2p_k$$ Ent(D)的值越小，则D纯度越高

“信息增益”（information gain）
$$Gain(D,a)=Ent(D)-\sum_{v=1}^V \frac{|D^v|}{|D|}Ent(D^v)$$

## 4.2.2 增益率
“增益率”（gain ratio）
$$Gain-ratio(D,a) = \frac{Gain(D,a)}{IV(a)}$$
其中 $$IV(a)=-\sum_{v=1}^V\frac{|D^v|}{|D|}log_2\frac{|D^v|}{|D|}$$称为a的“固定值”（intrinsic value）, 属性a的可能取值数目越多（即V越大），则IV（a）的值通常会越大。

4.2.3 基尼指数
CART决策树使用“基尼指数”（Gini index）来选择划分属性
$$Gini(D)=\sum_{k=1}^{|y|}\sum_{k'\neq{k}}p_kp_{k'}=1-\sum_{k=1}^{|y|}p_k^2$$

Gini(D)越小，数据集D的纯度越高

##4.3 剪枝处理（pruning）
剪枝（pruning）是决策树学习算法对付“过拟合”的主要手段。
基本策略有“预剪枝”（prepruning）和“后剪枝”（post-pruning）

## 4.4 连续与缺失值
### 4.4.1 连续值处理



