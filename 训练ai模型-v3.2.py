
# ==========================================
# MOSFET AI电学特性预测模拟器
# Version 1.0
# ==========================================

# 1. 导入所需库
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# 2. MOSFET参数设置与数据生成
# ==========================================

Vth = 1.0
K = 0.001

np.random.seed(42)

X = []
y = []

for i in range(2000):

    Vgs = np.random.uniform(0, 5)
    Vds = np.random.uniform(0, 5)

    Vov = Vgs - Vth

    if Vgs <= Vth:
        Id = 0

    elif Vds < Vov:
        Id = K * (Vov * Vds - Vds**2 / 2)

    else:
        Id = K * Vov**2 / 2

    X.append([Vgs, Vds])
    y.append(Id)

print("数据生成完成！")
print("数据总量：", len(X))


# ==========================================
# 3. 划分训练集和测试集
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("训练集数量：", len(X_train))
print("测试集数量：", len(X_test))


# ==========================================
# 4. 创建并训练随机森林模型
# ==========================================

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("AI模型训练完成！")


# ==========================================
# 5. 模型预测与性能评价
# ==========================================

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("平均绝对误差 MAE：", round(mae * 1000, 6), "mA")
print("决定系数 R²：", round(r2, 6))


# ==========================================
# 6. 绘制真实值与预测值对比图
# ==========================================

y_true = np.array(y_test) * 1000
y_predict = y_pred * 1000

plt.figure(figsize=(8, 6))

plt.scatter(
    y_true,
    y_predict,
    label="AI Prediction"
)

plt.plot(
    [0, 8],
    [0, 8],
    "r--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Id (mA)")
plt.ylabel("Predicted Id (mA)")
plt.title("MOSFET AI Prediction")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ==========================================
# 7. AI预测MOSFET输出特性曲线
# ==========================================

Vgs_values = [2, 3, 4, 5]

Vds_list = np.linspace(0, 5, 101)

plt.figure(figsize=(9, 6))

for Vgs in Vgs_values:

    X_new = [[Vgs, Vds] for Vds in Vds_list]

    Id_pred = model.predict(X_new) * 1000

    plt.plot(
        Vds_list,
        Id_pred,
        label=f"Vgs = {Vgs} V"
    )

plt.xlabel("Vds (V)")
plt.ylabel("Id (mA)")

plt.title("MOSFET AI Output Characteristics")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print("MOSFET AI模拟器运行完成！")
