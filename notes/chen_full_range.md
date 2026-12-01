# 全体偶数的陈氏 \(1+2\) 推进记录

本文件保留此前的 \(1+2\) 推导。当前研究目标见[全范围 \(1+1.9\)](chen_one_nine_full_range.md)。

目标是证明对每个偶数 \(N\ge4\)，有 \(N=p+m\)，其中 \(p\) 为素数、\(m\ge2\)、\(\Omega(m)\le2\)。按此前讨论，直接使用 Dirichlet GRH。已发表的二元哥德巴赫计算覆盖到 \(4\cdot10^{18}\)。Bordignon–Starichkova 给出 GRH 下的大数端定理。Hubbard 的预印本把大数端推进到 \(\exp(\exp(13.375))\)，其 Lean 归约以解析筛法定理为输入。本文给出加平滑权的陈氏切换和两个 Selberg 上筛余项估计，尚未闭合中间区间。[有限计算](https://www.ams.org/mcom/2014-83-288/S0025-5718-2013-02787-1/S0025-5718-2013-02787-1.pdf) · [显式陈氏定理](https://link.springer.com/article/10.1007/s11139-024-00866-x) · [Hubbard v4](https://hexagonmath.org/pdf/2610.00560v4)

## 1. 对整个陈氏不等式加同一个权

令 \(y=N^{1/3}\)、\(3\le z<y\)、\(P_N(v)=\prod_{\ell<v,\,\ell\nmid N}\ell\)，乘积遍历素数。取固定 \(\sigma>0\)，设

\[
w(u)=\begin{cases}u^\sigma\log^2(1/u)/2,&0<u<1,\\0,&\text{其余 }u.\end{cases}
\qquad
I_w=\int_0^1w(u)\,du=\frac1{(1+\sigma)^3}.
\]

在 \(m=N-p>0\)、\(p\) 为素数、\(p\nmid N\) 的序列上，每个 \(m\) 的权为 \(w(m/N)\)。令 \(S_w\) 为对小于 \(z\) 的素数筛后的质量，\(T_w\) 为 \(\sum_{z\le q<y}S_w(q\mid m)\)，\(Q_w\) 为 \(\sum_{z\le q<y}S_w(q^2\mid m)\)。令 \(B_w\) 为其上满足

\[
m=q_1q_2q_3,\qquad z\le q_1<y\le q_2\le q_3
\]

的质量。记 \(R_{2,w}\) 为 \(m\ge2,\ \Omega(m)\le2\) 的质量。逐个 \(m\) 比较给出

\[
2R_{2,w}\ \ge\ 2S_w-T_w-B_w-Q_w-2w(1/N).\tag{1}
\]

筛后若 \(\Omega(m)\ge3\)，则至少有一个小于 \(y\) 的素因子，否则 \(m\ge y^3=N\)。若按重数至少有两个小于 \(y\) 的素因子，\(T_w+Q_w\) 至少扣两次。若恰有一个，则至多另有两个素因子，因为 \(z y^3>N\)，这时由 \(T_w+B_w\) 各扣一次。\(m=1\) 至多贡献 \(2w(1/N)\)。这个论证允许 \(m\) 为素数平方。

## 2. Selberg 权重的两个精确公式

对 \(d\mid P_N(v)\)，设 \(g(d)=1/\varphi(d)\)、\(h(d)=\prod_{\ell\mid d}(\ell-2)^{-1}\)，并令

\[
G_v(R)=\sum_{d\le R,\,d\mid P_N(v)}h(d),\qquad
G_{v,d}(R)=\sum_{k\le R,\,k\mid P_N(v),\,(k,d)=1}h(k).
\]

Selberg 最优权是 \(\lambda_d=\mu(d)h(d)G_{v,d}(R/d)/(g(d)G_v(R))\)，支撑为 \(d\mid P_N(v),\ d\le R\)。它满足 \(\lambda_1=1\)、\(|\lambda_d|\le1\)，二次型 \(\sum_{d,e}\lambda_d\lambda_e g([d,e])\) 等于 \(1/G_v(R)\)。为看出最后一个结论，取独立 Bernoulli 变量 \(X_\ell\) 使 \(\Pr(X_\ell=1)=g(\ell)\)，设 \(Y_\ell=(X_\ell-g(\ell))/\sqrt{g(\ell)(1-g(\ell))}\)、\(Y_d=\prod_{\ell\mid d}Y_\ell\)。在由 \(d\le R\) 的乘积生成的空间中，满足 \(W(0)=1\) 的最小均方多项式是 \(W(X)=G_v(R)^{-1}\sum_dY_d(0)Y_d(X)\)。展开得上述权重。\(|\lambda_d|\le1\) 则由 \(G_v(R)\ge G_{v,d}(R/d)\sum_{e\mid d}h(e)=G_{v,d}(R/d)h(d)/g(d)\) 得到。

第一个公式控制全部余项的总系数。

\[
\sum_d|\lambda_d|
=\frac1{G_v(R)}\sum_{l\le R,\,l\mid P_N(v)}l h(l)
\le\frac{eR}{G_v(R)}.\tag{2}
\]

把权重式绝对值求和后令 \(l=dk\)，用 \(\sum_{d\mid l}1/g(d)=l\)。上界来自 \(l h(l)=\prod_{\ell\mid l}(1+2/(\ell-2))\)，展开后对整数倍数求和，得到 \(\sum l h(l)\le R\prod_{\ell>2}(1+2/[\ell(\ell-2)])\le eR\)。末步用所有大于 1 的奇数代替素数，级数望远镜求和为 1。记 \(W_m=\sum_{[d,e]=m}|\lambda_d\lambda_e|\)，则

\[
\sum_m W_m\le (eR/G_v(R))^2,\qquad
\sum_m\frac{W_m}{m}
=\sum_k\varphi(k)\Big(\sum_{k\mid d}\frac{|\lambda_d|}{d}\Big)^2
\le(1+\log R)^3.\tag{3}
\]

等式使用 \((d,e)=\sum_{k\mid d,\,k\mid e}\varphi(k)\)。最后一项也可直接写成对 \(k=(d,e)\) 的三个调和和的上界。实际余项的系数是 \(\rho_m=\sum_{[d,e]=m}\lambda_d\lambda_e\)，因而有限常数计算可用 \(|\rho_m|\le W_m\)。

第二个公式精确计算切换项中已知 \(\ell\nmid b\) 时的主项。若 \(\ell\mid P_N(v)\)，取 \(X_\ell=0\)，则

\[
\mathbb E[W^2\mid X_\ell=0]
=\frac1{G_v(R)}\left(1+\frac{h(\ell)(1+h(\ell))G_{v,\ell}(R/\ell)}{G_v(R)}\right)
\le\frac{1+h(\ell)}{G_v(R)}.\tag{4}
\]

固定 \(X_\ell=0\) 后，基底 \(Y_k(X)Y_k(0)\) 在 \((k,\ell)=1\) 时的系数乘上 \(1+h(\ell)\mathbf1_{k\le R/\ell}\)。平方取期望，再使用 \(G_v(R)=G_{v,\ell}(R)+h(\ell)G_{v,\ell}(R/\ell)\)，得到等式。若 \(\ell>R\)，修正项为零。

## 3. 三素因子切换的有限余项

只取不整除 \(N\) 的素数，记 \(U=[z,y)\)、\(V=[y,H]\)、\(J_+=\(H,N/(zy)]\)，其中 \(H=\sqrt{N/z}\)。以下区间符号同时表示区间内允许的素数集合。若三素因子乘积小于 \(N\)，则 \(q_2,q_3\) 至少有一个不超过 \(H\)。所以按 \(q_2\le q_3\) 计数恰等于三部分之和。

- \(U\times V\times J_+\) 的全部乘积。
- \(U\times V\times V\) 的一半。
- \(U\times V\times V\) 中 \(q_2=q_3\) 的另一半。

每项都保留同一个权 \(w(q_1q_2q_3/N)\)，越过乘积界的权自动为零。对角线的质量至多 \(\|w\|_\infty N/(y-1)\)，因为按 \(q_2\ge y\) 求和，每个 \(q_2\) 最多有 \(N/q_2^2\) 个 \(q_1\)。切换后筛 \(b=N-q_1q_2q_3\) 的素数 \(\ell<y\)。素数 \(b<y\) 在筛前另行扣出，代价至多 \(\pi(y)\|w\|_\infty\)。

对 \(J\in\{V,J_+\}\)、\(m\mid P_N(y)\)，令 \(E_{m,J}\) 是 \(U\times V\times J\) 中 \(q_1q_2q_3\equiv N\pmod m\) 的加权质量减去主特征项。该主项是各 \(q_1\nmid m\) 的加权质量乘 \(1/\varphi(m)\)。记

\[
\Delta_J(x;m)=\max_{\chi\ne\chi_0\, (\bmod m)}\left|\sum_{p\in J,\,p\le x}\chi(p)\right|,
\quad A_J(m)=\frac{\Delta_J(b;m)}{\sqrt b},\quad
B_J(m)=\int_a^b\frac{\Delta_J(x;m)}{x^{3/2}}\,dx,
\]

其中 \(a,b\) 是 \(J\) 的实数端点。无非主特征或无素数时相关项取零。再记 \(H_K=\sum_{p\in K}1/p\) 以及 \(\eta=\sigma+1/2\)。则

\[
|E_{m,J}|\le
\frac{\sqrt{N H_UH_V}}{\pi\eta^2}
\left(1+\frac{H}{2m}\right)
\big[A_J(m)+(\eta+1/2)B_J(m)\big].\tag{5}
\]

证明使用绝对收敛的 Mellin 恒等式

\[
w(u)=\frac1{2\pi}\int_{\mathbb R}\frac{u^{-1/2-it}}{(\eta+it)^3}\,dt\qquad (u>0).
\]

对三个变量应用模 \(m\) 的特征正交。第三个变量的特征和经部分求和至多 \(A_J(m)+(1/2+|t|)B_J(m)\)。对前两个变量使用 Cauchy–Schwarz 和特征 Parseval。在 \(K=U,V\) 内，同一剩余类至多有 \(1+H/(2m)\) 个素数，因为这些素数为奇数且 \(m\) 为奇数。故 \(\varphi(m)^{-1}\sum_\chi|\sum_{p\in K}\chi(p)p^{-1/2-it}|^2\le(1+H/(2m))H_K\)。将两个二阶矩与第三个变量的估计相乘，积分用 \(\int_\mathbb R (\eta^2+t^2)^{-3/2}dt=2/\eta^2\) 及 \(\int_\mathbb R |t|(\eta^2+t^2)^{-3/2}dt=2/\eta\)，得到 (5)。

令 \(M_w\) 为全部满足 \(z\le q_1<y\le q_2\le q_3\) 且 \((q_1q_2q_3,N)=1\) 的三素因子加权质量。Selberg 上筛和 (4) 给出有限界

\[
B_w\le\frac{1+1/(z-2)}{G_y(R)}M_w
+\sum_m|\rho_m|\big(|E_{m,J_+}|+\tfrac12|E_{m,V}|\big)
+\|w\|_\infty\left(\frac{N}{2(y-1)}+\pi(y)\right).\tag{6}
\]

实际计算主项时，可以按 \(q_1\) 用 (4) 的等式。式 (5) 与 (6) 保持双曲线下的整数乘积条件，因而无需为矩形覆盖多出的三素数付主项代价。

## 4. 回代后的正主项与可用筛层

取 \(L=\log N\)、\(z=N^\alpha\)、\(\alpha=11/100\)，并记陈氏奇异因子

\[
C_N=2\prod_{p>2}\left(1-\frac1{(p-1)^2}\right)
\prod_{p\mid N,\,p>2}\frac{p-1}{p-2}.
\]

固定任意 \(\epsilon>0\)，设 \(D_S=\sqrt N/L^{3+\epsilon}\)、\(D_T=\sqrt N/L^{1+\epsilon}\)、\(D_B=\sqrt N/L^{2+\epsilon}\)。以下是 \(N\to\infty\) 的一致估计，归一化尺度为 \(2C_N I_w N/L^2\)。

**\(S_w\)**。记 \(A_w=\sum_{p<N,\,p\nmid N}w((N-p)/N)\)。GRH 的显式公式给出模 \(d\le\sqrt N\)、\((d,N)=1\) 的素数计数误差 \(O(\sqrt N L)\)，在 \(p\) 的所有前缀上一致，经部分求和仍为同阶。这里 \(w\) 的总变差为 \(2\|w\|_\infty\)，排除 \(p\mid N\) 只产生 \(O(L)\) 误差。于是线性下筛的总余项为 \(O(D_S\sqrt N L)\)。筛密度为 \(C_N e^{-\gamma}/\log z\,(1+o(1))\)，而 \(A_w\sim I_w N/L\)。用 \(F(s)\ge2e^\gamma/s\) 和 \((sf(s))'=F(s-1)\) 得 \(sf(s)\ge2e^\gamma\log(s-1)\) 对 \(s>2\) 成立。因此归一化的 \(2S_w\) 下界是 \(4\log(\tfrac1{2\alpha}-1)+o(1)\)。[Dirichlet GRH 特征和显式界](https://arxiv.org/abs/2003.01925) · [线性筛函数与下界](https://tigerweb.towson.edu/akumchev/distributionofprimesnotes.pdf)

**\(T_w\)**。对每个 \(q\in[z,y)\) 且 \(q\nmid N\)，使用 \(v=z\) 和 \(R_q=\sqrt{D_T/q}\) 的 Selberg 权。主项为 \(A_w/[(q-1)G_z(R_q)]\)。每个展开模数为 \(q[d,e]\le D_T\)。由 (2)，总余项为

\[
O\left(\sqrt N L\sum_{z\le q<y}\frac{R_q^2}{G_z(R_q)^2}\right)
=O\left(\frac{C_N^2 D_T\sqrt N}{L}\right).
\]

令 \(t=\log q/L\)、\(r=(1/2-t)/2\)。\(G_z(R_q)=(L/C_N)(g_\alpha(r)+o(1))\)，其中

\[
g_\alpha(r)=\begin{cases}r,&r\le\alpha,\\2r-\alpha-r\log(r/\alpha),&r>\alpha.\end{cases}
\]

证明如下。去掉素数上限时，\(G_\infty(X)=C_N^{-1}\log X+O((1+\log\log N)^2)\)。将其求和函数与 \(n\mapsto1/n\) 作 Dirichlet 卷积分解，卷积的另一因子 \(k\) 的局部系数在 \(p\nmid N\) 为 \(k(p)=1/(p-2)-1/p,\ k(p^2)=-1/[p(p-2)]\)，在 \(p\mid N\) 为 \(k(p)=-1/p\)，更高次幂为零。绝对对数矩 \(\sum |k(n)|(1+\log n)\ll(1+\log\log N)^2\)，由 Mertens 估计和在 \(\log N\) 处分割 \(p\mid N\) 得到。卷积的调和和给出上述公式。由于 \(R_q<z^2\)，每个被截去的平方自由整数仅有一个 \(p\ge z\)。写成 \(p d\) 后 \(d<p\)，截去的和恰为 \(\sum_{z\le p\le R_q,\,p\nmid N}h(p)G_\infty(R_q/p)\)。由素数倒数和，归一化后的扣减是 \(\int_\alpha^r(r-u)du/u\)（若 \(r\le\alpha\) 则为零）。这也说明不能在 \(R_q>z\) 时直接用未截断的主项。归一化的 \(T_w\) 上界为

\[
\int_\alpha^{1/3}\frac{dt}{2t\,g_\alpha((1/2-t)/2)}+o(1).\tag{7}
\]

**\(B_w\)**。取 \(R=\sqrt{D_B}<y\)，所以 \(G_y(R)=G_\infty(R)\)。GRH 给出 \(A_J(m)+B_J(m)\ll L^2\) 一致于 \(m\le D_B\)。命名中的 \(B_J\) 为 (5) 的积分。具体而言，未加权的非主特征素数前缀和为 \(O(\sqrt x L)\)，只需 \(x\ge y\)，排除整除 \(N\) 的素数仍在同一误差内。对 (5) 用 (3) 求和，切换总余项为

\[
O\left(\sqrt N L^2\left[\frac{R^2}{G_y(R)^2}+H(1+\log R)^3\right]\right)
=O\left(C_N^2D_B\sqrt N+N^{1-\alpha/2}L^5\right).
\]

这里 \(H_U,H_V=O(1)\)，且 \(C_N\ll1+\log\log N\)。所以两个上筛的新余项分别为 \(o(C_N N/L^2)\)。用 \(\sum W_m\le R^2\) 处理 \(B_w\) 时，第一项会多出两个对数因子。

主项 \(M_w\sim c(\alpha)I_w N/L\)，其中

\[
c(\alpha)=\int_\alpha^{1/3}\int_{1/3}^{(1-u)/2}\frac{dv\,du}{uv(1-u-v)}
=\int_\alpha^{1/3}\frac{\log(2-3u)}{u(1-u)}\,du.
\]

对 \(q_3\) 用素数定理并令 \(x=q_1q_2q_3/N\)、\(u=\log q_1/L,\ v=\log q_2/L\)。在 \(u+2v\le1-\delta\) 时，\(q_3\ge q_2\) 对应的 \(x\) 下限趋于零，\(\log q_3/L=1-u-v+o(1)\) 对固定 \(x\in[\delta,1]\) 一致。两个边界条带的贡献可用 \(\pi(X)\ll X/\log X\)、有界 \(w\) 及素数倒数和控制，然后令 \(\delta\downarrow0\)。排除整除 \(N\) 的素因子减少的质量为 \(O(N L^2/z)\)，逐个固定此因子，再用整数乘积计数即可。由 (6)，归一化的 \(B_w\) 上界为 \(2c(\alpha)+o(1)\)。\(Q_w\le\|w\|_\infty N/(z-1)\) 则可直接用倍数计数。

综上，(1) 的归一化右端至少为 \(\Delta+o(1)\)，其中

\[
\Delta=4\log\Big(\frac1{2\alpha}-1\Big)
-\int_\alpha^{1/3}\frac{dt}{2t\,g_\alpha((1/2-t)/2)}-2c(\alpha)>0.076.
\]

附带脚本用有理区间和积分上和验证末式。因此在摊薄对数损失后，仍有严格的正主项余量。这给出另一条适用于充分大 \(N\) 的论证，其经典外部输入是线性筛、GRH 显式公式和素数定理。以上 \(O,o\) 的写法未给出数值门槛。

## 5. 左端点还有多少余量

先用旧参数 \(\alpha=1/8\) 测试尺度。在线性筛的理想主项模型中，让 \(S,T\) 都拥有 \(N^{1/2}\) 的筛层和零误差，则 \(2S-T\) 的系数为 \(4\log3-2\log6\)，单位仍为 \(2 C_N I_w N/L^2\)。若切换的 Selberg 层为 \(D_B=N^{\theta_B}\)，相应的 \(B\) 系数为 \(c(1/8)/\theta_B\)。两者比较要求

\[
\theta_B>\frac{c(1/8)}{4\log3-2\log6}\approx0.44774.
\]

在 \(N=4\cdot10^{18}\) 这意味着模型要求 \(D_B\gtrsim2.13\cdot10^8\)，即 \(R\gtrsim14603\)。同一点 \(\sqrt N/L^2\approx1.09\cdot10^6\)。这个比较只用于定位有限范围的难处，因为有限 \(G_y(R)\)、主项与实际误差都需重算。比如 \(R=14603\) 且筛中没有额外排除的奇素数时，(2) 的 \((\sum|\lambda_d|)^2\) 约为 \(1.81\cdot10^6\)，而 \(R^2\) 约为 \(2.13\cdot10^8\)。这一实例衡量筛权系数节省，未认证任何新偶数区间。

有限闭合还须给出对每个 \(N\) 一致的 \(S_w\) 下界，并把 (5) 中带权的非主特征余项压到 \(2S_w-T_w\) 留给 (6) 的预算内。可把上一轮从 \(1+3\) 稿件借鉴的有限混合下筛用于 \(S_w\)，其余项与本笔记的 \(T_w,B_w\) 用相同参数重新核算。新切换界已经具备有限输入格式，区间正性及与已发表端点重叠尚待证明。[有限混合筛的原稿](https://github.com/CGandGameEngineLearner/goldbach-proofs/blob/main/research/checkpoint/2026-11-27-one-plus-three/proof.md)
