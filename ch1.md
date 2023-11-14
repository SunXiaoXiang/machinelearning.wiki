#1.1 引言

机器学习所研究的的主要内容，是关于在计算机上从数据中产生“模型”（model）的算法，即“学习算法“（learning algorithm)

模型（model）：本课程中泛指从数据中学得的结果。有文献用“模型”指全局性结果（例如一棵决策树），而用“模式”指局部性结果（例如一条规则）。
学习算法（learning algorithm)

#1.2 基本术语
（） ：“一条记录”，例如（色泽=青绿；根蒂=蜷缩；敲声=沉闷）
= ： “取值为”，例如（色泽=青绿；根蒂=蜷缩；敲声=沉闷）
数据集（data set）：这组记录的集合
示例（instance）：”数据集“中每一条记录是关于一个事件或对象的描述，称之为一个示例（instance）或”样本“（sample）
样本（sample）：等同于”示例“（instance）
属性（attribute）：反映事件或对象在某方面的表现或性质的事项，例如"色泽" "根蒂" "敲声"，称为"属性" (attribute) 或"特征" (feature)。
特征（feature）：等同于“属性”（attribute）
属性值（attribute value）：属性上的取 值，例如"青绿" "乌黑"，称为"属性值" (attribute value).
属性空间（attribute space）：属性张成的空间，也叫“样本空间“（sample space）或输入空间
样本空间（sample space）：等同于”属性空间“（attribute space）
输入空间：等同于”属性空间“（attribute space） 或 “样本空间“（sample space）
特征向量（feature vector）：将N维属性描述成对象的N维坐标，每个对象在空间中有自己的一个坐标位置，空间中点就对应一个坐标向量，这样一个示例称为一个特征向量（feature vector）
维度（dimensionality）：一般地，令 D = {x1，x2，···， Xm } 表示包含 m 个示例的数据集，每个 示例由 d 个属性描述，则每个示例 Xi = (X1; X2; . . . ; Xd) 是 d 维样本空间 X 中的一个向量， Xi ε X， 其中 Xij 是 Xi 在第 j 个属性上的取值, d 称为样本xi的"维数" (dimensionality).
学习（learning）：从数据中学得模型的过程。
训练（training）：等同于“学习”（learning）。
训练数据（training data）：训练过程中使用的数据，称为”训练数据“
训练样本（training sample）：训练数据中的每一个样本称为”训练样本“
训练集（training set）：训练样本组成的集合，称为“训练集”（training set）
假设（hypothesis）：学得模型对应了关于数据的某种潜在的规律，称为“假设”（hypothesis）
真相或真实 ground-truth：这种潜在规律自身，称为“真相”或“真实”（ground-truth）
学习器（learner）：书中有时将模型称为“学习器”（learner），可看作学习算法在给定数据和参数空间上的实例化。

预测（prediction）
标记（label）：关于“示例”结果的信息，称为“标记”
样本（example）：拥有标记信息的示例，称为“样例”(Xi ， Yi) 表示第 i个样例。
标记空间（label space）：一般用(Xi ， Yi) 表示第 i 个样例 ， 其中yiεy 是示例 Xi 的标记， Y 是所有标记的集合， 亦称"标记空间" (label space)或"输出空间”
输出空间：等同于“标记空间”（label space）
分类（classification）：如需要预测的是离散值，此类学习任务称为分类。例如"好瓜" "坏瓜"
回归（regression）：如需要预测的是连续值，此类学习认为称为“回归”（regression）。例如西瓜甜度0.95，0.37。
二分类（binary classification）:只涉及两个类别的分类任务。
正类（positive class）：在“二分类”中，其中一个类。
反类（negative class）：在“二分类”中，另一个类。
多分类（multi-class classification）：涉及多个类别的分类任务，一般地，预测任务是希望通过对训练 集 {(X1, Y1) , (X2 , Y2) ,..., (Xm , Ym)} 进行学习，建立一个从输入空间 X 到输出 空间 y 的映射 f: X -> y. 对二分类任务，通常令 Y = {-1 ，十 1} 或 {O， l}; 对 多分类任务， IYI >2; 对回归任务， Y= lR，lR为实数集.
测试（testing）:学得模型后，使用其进行预测的过程。
测试样本（testing sample）：在测试过程中，被预测的样本。例如在学得 f 后，对测试例 X， 可得到其预测标记ν=f(x)。
聚类（clustering）：即将训练集中的西瓜分为若干组。每组称为一个“簇”（cluster）
簇（cluster）：每组称为一个“簇”（cluster）
监督学习（supervised learning）：根据训练数据是否拥有标记信息，学习认为可大致划分为”监督学习“（supervised learning）和”无监督学习“（unsupervised learning），分类和回归是监督学习的代表。
非监督学习（unsupervised learning）：根据训练数据是否拥有标记信息，学习认为可大致划分为”监督学习“（supervised learning）和”无监督学习“（unsupervised learning），聚类是无监督学习的代表。
泛化（generalization）：学得模型适用于新样本的能力，称为”泛化“（generalization）能力。具有强泛化能力的模型能很好地适用于整个样本空间.
分布（distribution）：通常假设样本空间中全 体样本服从 A个未知"分布" (distribution) Ð， 我们获得的每个样本都是独立 地从这个分布上采样获得的，即"独立同分布" (independent and identically distributed，简称 i.i.d.). 一般而言，训练样本越多，我们得到的关于 D 的信息越多，这样就越有可能通过学习获得具有强泛化能力的模型.

#1.3 假设空间
归纳（induction）：科学推理的两大基本手段，从特殊到一般的“泛化”（generalization）过程，即从具体的事实归结出一般性规则。
演绎（deduction）：科学推理的两大基本手段，从一般到特殊的"特化" (specialization)过程，即从基础原理推演出具体状况.例如，在数学公理系镜中，基于一组公理和推理规则推导出与之 相洽的定理，这是演绎;而"从样例中学习"显然是一个归纳的过程,因此亦称 "归纳学习" (inductive learning) .
归纳学习:有狭义与广义之分。广义的归纳学习大体相当于从样例中学习， 而狭义的归纳学习则要求从训练数据中学得概念 (concept) ，因此亦称为"概念学习"或"概念形成"
布尔概念学习：概念学习中最基本的。即对“是”、“不是”这样的可表示为0/1布尔值的目标概念的学习。
版本空间（version space）：可能有多个假设与训练集一致，即存在着一个与训练集一致的"假设集合"，我们称之为"版本空间"(version space).

#1.4 归纳偏好

”归纳偏好" (inductive bias)：机器学习 算法在学习过程中对某种类型假设的偏好，称为"归纳偏好" (inductive bias) ,或简称为"偏好"

归纳偏好可看作学习算法自身在一个可能很庞大的假设空间中对假设进 行选择的启发式或"价值观"那么，有没有一般性的原则来引导算法确立 "正确的"偏好呢? "奥卡姆剃刀" (Occam's razor)是一种常用的、自然科学 研究中最基本的原则，即"若有多个假设与观察一致，则选最简单的那个"如 果采用这个原则，并且假设我们认为"更平滑"意味着"更简单" (例如曲线 A 更易于描述，其方程式是 y = _X 2 + 6x + 1 ，而曲线 B 则要复杂得多) ，则在 图1.3 中我们会自然地偏好"平滑"的曲线 A.





