## 6.1 间隔与支持向量

给定训练样本集$D=(x_1,y_1),(x_2,y_2)\dots(x_m,y_m), y_i\in\{-1,1\}，$分类学习最近的想法就是基于训练集D在样本空间中找到一个划分超平面，将不同类型的样本分开。

$$w^Tx+b=0$$
其中 $w=(w_1;w_2;\dots;w_d)$为法向量，决定超平面的方向；b为位移项，决定了超平面与原点之间的距离。
样本空间任意点$x$到超平面$(w,b)$的距离可写为
$$r=\frac{|w^Tx+b|}{||w||}$$
假设$(x_i,y_i)\in D$,若$y_i=+1$，则$w^T+b>0$；若$y_i=-1$，则有$w^T+b<0$.
$$\left\{\begin{array}{rl}
w^Tx_i+b \geq {+1}, & y_i=+1 ;\\
w^Tx_i+b \leq {-1}, & y_i=-1 .\\
\end{array} \right. $$
“支持向量”（support vector），两个异类支持向量到超平面的和为
$$\gamma=\frac{2}{||w||}$$称为“间隔”（margin）

若要找到“最大间隔”（maximum margin）的划分超平面 $max_{w,b}\frac{2}{||w||}$,需要最大化$||w||^{-1}$，等价于最小化$||w||^{2}$,公式重写为$min_{w,b}\frac{1}{2}||w||^2$,这就是支持向量机（Support Vector Machine，简称SVM）的基本型。
## 6.2 对偶问题
$$f(x)=w^Tx+b$$其中w和b是模型参数。
$$L(w,b,a)=\frac{1}{2}||w||^2+\sum_{i=1}^{m}a_i(1-y_i(w^Tx_i+b))$$
SMO算法（Sequential Minimal Optimization）
参数初始化后，重复执行以下两步，直至收敛
· 选取一对需更新的变量$a_i$和$a_j$
 固定$a_i$和$a_j$以外的参数， 获得更新后的$a_i$和$a_j$
## 6.3 核函数
常用核函数，线性核、多项式核、高斯核、拉普拉斯核、sigmoid核
