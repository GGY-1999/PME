# Probabilistic Mesh Estimation —— 基于随机模型和概率渲染的三角面场景重建算法
## 简介
认为三角面的定点具有一定的概率分布，通过蒙特卡洛积分的方式获得期望图像，与真实图像进行比较，优化定点的**分布**和**色彩**参数。实现逆渲染的目的。
![Basic Idea](./assets/BasicIdea.png)
算法的主要流程如下所示：
![Main Flow](./assets/MainFlow.png)