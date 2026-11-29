"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    # ax：matplotlib的子图对象，我们在这个画布上画图（一张大图里可以有多个ax子图）
    # xx, yy：网格坐标矩阵，np.meshgrid生成的，用来铺满整个绘图平面
    # region：网格上每个点对应的模型预测类别，contourf靠它填色
    # X：原始样本特征矩阵，这里只用2维特征（花瓣长、花瓣宽）
    # y：原始样本真实标签（类别）
    ax.contourf(xx, yy, region, alpha=0.35, cmap=cm.Pastel1)
    # contourf：填充等高线，用来画【模型的决策区域】
    # alpha=0.35：透明度0.35，底色淡一点
    # cmap=cm.Pastel1：配色方案，柔和浅色系区分不同类别区域
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cm.Set1, edgecolors="black", s=45)
    # scatter：绘制散点，画出【真实样本点】，X[:,0]：第一个特征（花瓣长度）作为x轴；X[:,1]：第二个特征（花瓣宽度）作为y轴
    #用标签数组 y 的值，决定每个散点是什么颜色
    #cmap=cm.Set1：散点配色，颜色对比更强，edgecolors="black"：每个散点加黑色描边，s=45：散点大小
    ax.set_xlabel(r"$x_3$ · Petal length (cm)")
    # 设置x轴标签，LaTeX格式 $x_3$，文字含义：花瓣长度，单位cm
    ax.set_ylabel(r"$x_4$ · Petal width (cm)")
    # 设置y轴标签，$x_4$：花瓣宽度，单位cm
    ax.set_xlim(xx.min(), xx.max())
    # x轴范围锁定为网格xx的最小、最大值
    ax.set_ylim(yy.min(), yy.max())
    # y轴范围锁定为网格yy的最小、最大值

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    # axes：多个子图对象组成的列表，一个类别对应一张子图
    # probabilities：网格上每个点对所有类别的预测概率，形状一般是 (网格行数,网格列数,类别数)
    # class_names：类别名称列表
    grid_shape = xx.shape  # 获取网格的形状（行数、列数）
    n_classes = len(class_names) # 一共有多少个类别
    norm = Normalize(vmin=0.0, vmax=1.0) # Normalize：数值归一化规则。概率范围固定0~1，所有子图共用同一套颜色标尺
    image_handles = [] # 列表，用来存每一张contourf绘图对象，后面给共用色条使用
    # 循环：同时遍历子图axes、类别名class_names；idx是当前类别序号
    for idx, (ax, species) in enumerate(zip(axes, class_names)):
        prob_plane = probabilities[..., idx]   # probabilities[..., idx]：取出当前这个类别的概率平面
        # ... 代表前面所有维度不变，只取第idx类的概率矩阵
        im = ax.contourf(xx, yy, prob_plane, norm=norm, cmap=cm.viridis)
        #prob_plane 是 `contourf` 用来画颜色深浅的数据。
        # norm=norm 强制颜色映射按照0~1来；cm.viridis是经典渐变色板：深色低概率、亮色高概率
        image_handles.append(im) #把当前绘图对象存入列表
        ax.set_title(f"$P$({species})") # 子图标题：P(类别名)
        ax.set_xlabel(r"$x_3$ · Petal length (cm)")
        ax.set_ylabel(r"$x_4$ · Petal width (cm)")
#添加共用颜色条（色标 / 色尺）**，用来告诉看图的人：图里不同颜色分别对应多大的预测概率。
    cbar = plt.colorbar(image_handles[0], ax=axes, shrink=0.72)
    # 给整套子图添加【共用的颜色条colorbar】，不需要每个子图单独一个色条
    # image_handles[0]：拿第一张图的映射规则作为基准；ax=axes 绑定全部子图
    # shrink=0.72：缩小色条长度，避免太长不好
    cbar.set_label("Predicted probability") # 色条标签：预测概率

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    # ax：3D子图对象（Axes3D）
    # model：训练好的线性二分类模型（比如逻辑回归）
    # X：三维特征样本，每一行分别是花萼宽、花瓣长、花瓣宽
    # y：样本真实标签（0/1二分类
    ax.scatter(X[:,0], X[:,1], X[:,2], c=y, cmap=cm.Set2, edgecolors="k", s=40)
    # 绘制三维散点：原始样本点
    # X[:,0],X[:,1],X[:,2] 分别作为x,y,z三个坐标轴
    # c=y：按标签上色；cm.Set2配色；edgecolors="k" 黑色描边；s=40点大小
    w2, w3, w4 = model.coef_[0]
    bias = model.intercept_[0]
    # 取出线性模型参数：权重w2,w3,w4 和偏置bias
    # 逻辑回归：w2*x2 + w3*x3 + w4*x4 + bias = 0 对应概率P=0.5的分界面
    x2_min, x2_max = X[:,0].min()-0.4, X[:,0].max()+0.4
    x3_min, x3_max = X[:,1].min()-0.4, X[:,1].max()+0.4
    # 确定x2、x3坐标轴范围，向外扩0.4留一点边距
    x2_grid, x3_grid = np.meshgrid(
        np.linspace(x2_min, x2_max, 32),
        np.linspace(x3_min, x3_max, 32)
    )
    # 在x2-x3平面生成网格，一共32×32个点
    #np.linspace(a,b,32)：在区间 [a,b]上均匀生成 32 个等间距数字
    #np.meshgrid()：把两组一维坐标，扩展成二维网格矩阵
    x4_grid = (- w2 * x2_grid - w3 * x3_grid - bias) / w4
    # w2*x2 + w3*x3 + w4*x4 + bias = 0  → P=0.5
    # 变形解出 x4：
    # w4*x4 = - w2*x2 - w3*x3 - bias
    # x4 = (- w2*x2 - w3*x3 - bias) / w4
    # x4_grid：网格上每一组(x2,x3)对应的决策面上的z值(x4)
    ax.plot_surface(x2_grid, x3_grid, x4_grid, alpha=0.32, color="lightgray")
    # 绘制3D曲面：就是P=0.5的线性决策平面
    # alpha=0.32透明度，浅灰色，不会挡住散点
    ax.set_xlabel(r"$x_2$ · Sepal width (cm)")
    ax.set_ylabel(r"$x_3$ · Petal length (cm)")
    ax.set_zlabel(r"$x_4$ · Petal width (cm)")
    ax.set_title("Decision plane $P(virginica)=0.5$")
    #设置三个坐标轴标签：花萼宽、花瓣长、花瓣宽，设置图标题

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    ax.scatter(X[:,0], X[:,1], X[:,2], c=y, cmap=cm.Set2, edgecolors="k", s=40) 
    # 画出原始数据集的样本散点，按真实标签上色，黑色描边
    nx, ny, nz = 11,15,11  # 三维网格：x2方向11个点，x3方向15个点，x4方向11个点
    lim_x2 = (X[:,0].min()-0.4, X[:,0].max()+0.4) 
    lim_x3 = (X[:,1].min()-0.4, X[:,1].max()+0.4)
    lim_x4 = (X[:,2].min()-0.4, X[:,2].max()+0.4)
 # 确定三个坐标轴的范围，在原始数据最小最大值基础上向外扩0.4留白
    g_x2, g_x3, g_x4 = np.meshgrid(
        np.linspace(*lim_x2, nx),
        np.linspace(*lim_x3, ny),
        np.linspace(*lim_x4, nz)
    )   # 三维meshgrid生成三维网格坐标矩阵 g_x2, g_x3, g_x4，形状 (ny, nx, nz)
    probes = np.column_stack([g_x2.ravel(), g_x3.ravel(), g_x4.ravel()])
    # ravel()：把三维矩阵压扁成一维；column_stack 拼起来，得到 N行3列的矩阵
    # probes = 空间中所有网格采样点，每一行是 [x2, x3, x4]，送入模型预测
    prob_all = model.predict_proba(probes)
    #对所有探针点预测：[P(负类), P(virginica)]
    p_virginica = prob_all[:,1]
    #取出正类 virginica 的预测概率
    norm = Normalize(vmin=0.0, vmax=1.0) # 统一颜色标尺：概率固定0~1
    scatter_probes = ax.scatter(
        probes[:,0], probes[:,1], probes[:,2],
        c=p_virginica, cmap=cm.viridis, norm=norm, alpha=0.55, s=14
    ) # 把这些网格探针点画成散点，颜色由P(virginica)决定，构成3D概率场
    cbar = plt.colorbar(scatter_probes, ax=ax, shrink=0.6)
    # 添加颜色条，说明颜色对应概率大小
    #scatter_probes存好了颜色映射规则，ax=ax把这根色条绑定到这个 3D 子图上，布局自动适配这个坐标轴
    #shrink缩放色条整体长度
    cbar.set_label(r"$P(virginica)$ at probe")
 # 三轴标签和标题
    ax.set_xlabel(r"$x_2$ · Sepal width (cm)")
    ax.set_ylabel(r"$x_3$ · Petal length (cm)")
    ax.set_zlabel(r"$x_4$ · Petal width (cm)")
    ax.set_title("3D probability field")


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    # 函数功能：动画帧绘制函数，直接用保存好的 w 和 b，画出这一轮的决策边界。每一轮 epoch 调用一次，刷新画布，就能看到决策边界随着训练慢慢变化。
    # state：字典，保存这一轮的训练快照：权重w、偏置b、当前轮次epoch、验证集精度acc
    # grid：提前生成好的网格 (xx, yy)
    # shape：网格原始形状
    # X, y：训练样本特征和标签；允许为空，为空时就只画决策区域、不画散点
    ax.clear() # 清空画布，画新的一帧
    xx, yy = grid 
    w = state["weights"] # 取出当前epoch的权重
    b = state["bias"]# 取出当前epoch的偏置
    probe_points = np.c_[xx.ravel(), yy.ravel()]
     # ravel()把网格压扁；np.c_按列拼接，拼成N行2列的探针点，送入线性计算
    logit_scores = probe_points @ w + b
     #线性计算：z = w·x + b，就是logit分数（逻辑回归的输入）
    pred_classes = (logit_scores > 0).astype(int).reshape(shape)
    # 核心判断：logit>0 → 预测正类（对应P>0.5）；转成整数0/1；reshape恢复网格形状给contourf
    ax.contourf(xx, yy, pred_classes, alpha=0.35, cmap=cm.Pastel1)
     # 填充决策区域底色
    if X is not None and y is not None:
        # 如果传入了样本，就绘制真实样本散点
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cm.Set1, edgecolors="black", s=45)

    ax.set_xlabel("Petal length (standardised)")
    ax.set_ylabel("Petal width (standardised)")
    ax.set_title(f"Epoch {state['epoch']}, Val Accuracy = {state['acc']:.3f}")