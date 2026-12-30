
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as font_manager
import csv
import io
from datetime import datetime

from matplotlib.patches import Rectangle, Polygon
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# ============================================================
# MOSFET AI LAB V3.2
# 教学介绍 + 交互式仿真 + 随机森林机器学习
# ============================================================

st.set_page_config(
    page_title="MOSFET AI 智能仿真实验室",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 1. 页面视觉样式
# ============================================================

# Streamlit Community Cloud 使用 Linux 环境。字体包由 packages.txt 安装，
# 这里直接定位字体文件并注册，避免仅按字体别名查找失败后回退到 DejaVu Sans。
import os
import glob

_CJK_FONT_PATHS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]

_CJK_FONT_PATH = next((p for p in _CJK_FONT_PATHS if os.path.isfile(p)), None)
if _CJK_FONT_PATH is None:
    # 兼容不同 Linux 发行版的字体安装目录。
    _matches = glob.glob("/usr/share/fonts/**/*NotoSansCJK*", recursive=True)
    _CJK_FONT_PATH = next((p for p in _matches if p.lower().endswith((".ttc", ".otf", ".ttf"))), None)

if _CJK_FONT_PATH:
    # 将字体文件显式加入 Matplotlib 字体管理器，并使用字体文件内部的真实 family 名称。
    font_manager.fontManager.addfont(_CJK_FONT_PATH)
    _CJK_FONT_NAME = font_manager.FontProperties(fname=_CJK_FONT_PATH).get_name()
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [_CJK_FONT_NAME, "DejaVu Sans"]
else:
    # 本地 Windows 环境的回退；云端若未找到字体，日志会明确暴露该问题。
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]

plt.rcParams["axes.unicode_minus"] = False


st.markdown("""
<style>

/* 网页整体背景 */
.stApp {
    background-color: #F4F7FC;
}

/* 页面宽度和间距 */
.block-container {
    max-width: 1250px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

/* 标题颜色 */
h1, h2, h3 {
    color: #183B65;
}

/* 正文 */
p {
    color: #52647A;
    line-height: 1.8;
}

/* 侧边栏 */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E4EAF2;
}

/* 数据展示卡片 */
[data-testid="stMetric"] {
    background-color: #FFFFFF;
    border: 1px solid #E4EAF2;
    padding: 15px;
    border-radius: 12px;
}

/* 教学卡片 */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E3EAF2;
    border-radius: 16px;
    padding: 16px;
    box-shadow: 0 3px 12px rgba(30, 60, 100, 0.05);
}

/* 按钮 */
.stButton > button {
    background-color: #2878D0;
    color: white;
    border-radius: 10px;
    border: none;
    min-height: 42px;
    font-weight: 600;
}

/* 鼠标悬停 */
.stButton > button:hover {
    background-color: #155AA5;
    color: white;
}

/* 分隔线 */
hr {
    border-color: #E2EAF3;
}

</style>
""", unsafe_allow_html=True)



# ============================================================
# 2. MOSFET 理论参数与计算函数
# ============================================================

VTH = 1.0
K = 0.001


def calculate_current(Vgs, Vds):
    """计算理想长沟道增强型 NMOS 漏极电流，单位 A。"""

    Vov = Vgs - VTH

    if Vgs <= VTH:
        return 0.0

    elif Vds < Vov:
        return K * (
            Vov * Vds - (Vds ** 2) / 2
        )

    else:
        return K * Vov ** 2 / 2


def determine_region(Vgs, Vds):
    """根据电压判断 MOSFET 工作区域。"""

    Vov = Vgs - VTH

    if Vgs <= VTH:
        return "截止区"

    elif Vds < Vov:
        return "线性区"

    else:
        return "饱和区"


def explain_region(region):

    explanations = {

        "截止区": (
            "栅源电压尚未超过阈值电压，"
            "栅极下方没有形成明显的反型沟道。"
            "在本项目采用的理想模型中，漏极电流为零。"
        ),

        "线性区": (
            "栅源电压已经超过阈值电压，"
            "源极与漏极之间形成连续沟道。"
            "此时增加漏源电压，漏极电流也会随之增加。"
        ),

        "饱和区": (
            "漏端附近的反型沟道逐渐变窄并发生夹断。"
            "在理想长沟道模型中，漏极电流近似保持稳定。"
        )
    }

    return explanations[region]


# ============================================================
# 3. 训练随机森林 AI 模型
# ============================================================

@st.cache_resource
def train_ai_model():

    """
    生成理论教学数据，并训练随机森林回归模型。

    输入特征：
    Vgs、Vds

    输出目标：
    Id
    """

    rng = np.random.default_rng(42)

    sample_count = 3000

    Vgs_values = rng.uniform(
        0.0, 5.0, sample_count
    )

    Vds_values = rng.uniform(
        0.0, 5.0, sample_count
    )

    X = np.column_stack((
        Vgs_values,
        Vds_values
    ))

    y = np.array([
        calculate_current(vgs, vds)
        for vgs, vds in zip(Vgs_values, Vds_values)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=120,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    r2 = r2_score(
        y_test, predictions
    )

    return model, mae, r2, X_test, y_test, predictions


# ============================================================
# 4. 动态绘制 MOSFET 内部结构
# ============================================================

def draw_mosfet_structure(Vgs, Vds):

    region = determine_region(Vgs, Vds)

    fig, ax = plt.subplots(figsize=(9, 4.8))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # P 型衬底

    ax.add_patch(
        Rectangle(
            (0.5, 0.3), 9, 2.0,
            facecolor="#DCEAF7",
            edgecolor="#6485A5",
            linewidth=2
        )
    )

    # 源极和漏极

    ax.add_patch(
        Rectangle(
            (1.0, 1.55), 1.8, 0.75,
            facecolor="#65B5E8",
            edgecolor="#2878B8",
            linewidth=2
        )
    )

    ax.add_patch(
        Rectangle(
            (7.2, 1.55), 1.8, 0.75,
            facecolor="#65B5E8",
            edgecolor="#2878B8",
            linewidth=2
        )
    )

    # 栅氧化层

    ax.add_patch(
        Rectangle(
            (2.8, 1.95), 4.4, 0.12,
            facecolor="#75D4CC",
            edgecolor="#269B94"
        )
    )

    # 栅极

    ax.add_patch(
        Rectangle(
            (3.2, 2.65), 3.6, 0.55,
            facecolor="#64748B",
            edgecolor="#334155",
            linewidth=2
        )
    )

    # 根据工作区域绘制沟道

    if region == "线性区":

        ax.add_patch(
            Rectangle(
                (2.8, 1.30), 4.4, 0.24,
                facecolor="#16A69A",
                edgecolor="#087F78",
                linewidth=1.5
            )
        )

        channel_text = "连续反型沟道已经形成"

    elif region == "饱和区":

        ax.add_patch(
            Polygon(
                [
                    (2.8, 1.30),
                    (5.8, 1.30),
                    (6.35, 1.34),
                    (6.75, 1.43),
                    (7.0, 1.52),
                    (6.65, 1.55),
                    (2.8, 1.55)
                ],
                closed=True,
                facecolor="#16A69A",
                edgecolor="#087F78",
                linewidth=1.5
            )
        )

        channel_text = "沟道在漏端附近逐渐变窄并发生夹断"

    else:

        channel_text = "栅极下方尚未形成明显的反型沟道"

    # 结构标签

    ax.text(
        1.9, 2.42, "Source",
        ha="center", fontsize=11, color="#24577F"
    )

    ax.text(
        8.1, 2.42, "Drain",
        ha="center", fontsize=11, color="#24577F"
    )

    ax.text(
        5.0, 3.35, "Gate",
        ha="center", fontsize=12, weight="bold"
    )

    ax.text(
        5.0, 2.02, "Gate Oxide",
        ha="center", fontsize=9, color="#087F78"
    )

    ax.text(
        5.0, 0.65,
        "P-type Substrate（P型衬底）",
        ha="center", fontsize=12, color="#365A7B"
    )

    ax.text(
        5.0, 3.85,
        f"NMOS Structure - {region}",
        ha="center", fontsize=15, weight="bold"
    )

    ax.text(
        5.0, 0.05,
        channel_text,
        ha="center", fontsize=10, color="#087F78"
    )

    ax.text(
        5.0, 4.35,
        f"Vgs = {Vgs:.2f} V     Vds = {Vds:.2f} V",
        ha="center", fontsize=11, color="#2878B8"
    )

    ax.set_xlim(0, 10)
    ax.set_ylim(-0.2, 4.7)

    ax.axis("off")

    fig.tight_layout()

    return fig


# ============================================================
# 5. 实验任务参数设置
# ============================================================

def set_task_parameters():

    task = st.session_state.get(
        "task_selection_v31",
        "实验01：进入截止区"
    )

    presets = {

        "实验01：进入截止区": (0.5, 1.5),

        "实验02：进入线性区": (3.0, 1.0),

        "实验03：进入饱和区": (3.0, 3.0)

    }

    vgs, vds = presets[task]

    st.session_state["experiment_vgs_v31"] = vgs

    st.session_state["experiment_vds_v31"] = vds


# ============================================================
# 教学弹窗：统一的中央介绍窗口
# ============================================================

@st.dialog("MOSFET 知识讲解", width="large")
def show_detail(title, description, working, analogy, formula=None):

    st.subheader(title)

    st.write(description)

    st.divider()

    st.markdown("### ⚙️ 它是如何工作的？")

    st.write(working)

    if formula:

        st.markdown("### 📐 相关公式")

        st.latex(formula)

    st.markdown("### 💡 通俗理解")

    st.info(analogy)

    st.caption("MOSFET AI LAB · 交互式教学")


# ============================================================
# 6. 侧边栏导航
# ============================================================

st.sidebar.markdown("# ⚡ MOSFET AI LAB")

st.sidebar.caption(
    "智能半导体教学与仿真实验室"
)

st.sidebar.divider()

st.sidebar.subheader("实验室导航")

pages = [
    "01 认识 MOSFET",
    "02 工作原理",
    "03 交互式虚拟实验",
    "04 AI 智能实验中心",
    "05 知识拓展与实验课堂"
]

selected_page = st.sidebar.radio(
    "选择学习模块",
    pages,
    key="main_navigation_v31"
)

st.sidebar.divider()

st.sidebar.success(
    "V3.2 实验室已启动"
)

st.sidebar.markdown("### 项目技术")

st.sidebar.caption(
    "Python\n\n"
    "Streamlit\n\n"
    "NumPy\n\n"
    "Matplotlib\n\n"
    "Scikit-learn"
)

st.sidebar.divider()

st.sidebar.caption(
    "MOSFET AI LAB V3.2"
)


# ============================================================
# 7. 首页标题
# ============================================================

st.markdown(
    "<h1 style='color:#183B65;'>"
    "⚡ MOSFET 智能仿真实验室"
    "</h1>",
    unsafe_allow_html=True
)

st.write(
    "从认识半导体器件，到亲手完成虚拟实验，"
    "探索 MOSFET 的电学特性与人工智能技术。"
)

st.divider()


# ============================================================
# 页面 01：认识 MOSFET
# ============================================================


if selected_page == "01 认识 MOSFET":

    st.header("📘 认识 MOSFET")

    st.write(
        "在开始实验之前，让我们先认识今天的研究对象。"
        "点击下方卡片，可以了解每个电极和电学参数的具体作用。"
    )

    st.divider()

    st.subheader("一、什么是 MOSFET？")

    st.write(
        "MOSFET 是金属氧化物半导体场效应晶体管，"
        "是一种利用电场控制电流的半导体器件。"
        "它广泛应用于处理器、存储芯片和电源管理电路。"
    )

    st.info(
        "简单来说，MOSFET 可以通过栅极电压，"
        "控制源极和漏极之间的电流。"
    )

    st.divider()

    
    st.subheader("二、MOSFET 的三个电极")

    st.write(
        "MOSFET 有三个重要电极，它们各自承担不同的作用。"
        "点击卡片按钮，了解它们的结构和工作原理。"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("## 🔵 Gate")

            st.subheader("栅极")

            st.caption("GATE · 控制电极")

            st.write("负责控制沟道的形成。")

            if st.button(
                "了解栅极 →",
                key="gate_detail_v31"
            ):

                show_detail(
                    "Gate（栅极）",
                    "栅极是 MOSFET 的控制电极。"
                    "通过改变栅源电压 Vgs，"
                    "可以改变栅极下方沟道的形成状态。",
                    "对于增强型 NMOS，当 Vgs 超过阈值电压 Vth 时，"
                    "栅极下方会形成反型沟道，"
                    "使源极和漏极之间能够导电。",
                    "可以把栅极理解为道路的控制开关，"
                    "它决定道路是否形成。",
                    r"V_{GS}>V_{th}"
                )

    with col2:

        with st.container(border=True):

            st.markdown("## 🟢 Source")

            st.subheader("源极")

            st.caption("SOURCE · 载流子入口")

            st.write("载流子进入沟道的一端。")

            if st.button(
                "了解源极 →",
                key="source_detail_v31"
            ):

                show_detail(
                    "Source（源极）",
                    "源极是 MOSFET 的主要电流端口之一。"
                    "在本项目讨论的 NMOS 工作情形中，"
                    "可以把它理解为电子进入沟道的一端。",
                    "当沟道形成后，电子在电场作用下"
                    "从源极向漏极方向运动，"
                    "形成漏极电流。",
                    "可以把源极理解为一条道路的入口，"
                    "电子从这里进入导电通道。",
                    None
                )

    with col3:

        with st.container(border=True):

            st.markdown("## 🟠 Drain")

            st.subheader("漏极")

            st.caption("DRAIN · 载流子出口")

            st.write("载流子离开沟道的一端。")

            if st.button(
                "了解漏极 →",
                key="drain_detail_v31"
            ):

                show_detail(
                    "Drain（漏极）",
                    "漏极是 MOSFET 的另一个主要电流端口。"
                    "在本项目讨论的 NMOS 工作情形中，"
                    "电子向漏极方向运动。",
                    "漏源电压 Vds 会影响沟道中的"
                    "载流子运动和漏极电流。",
                    "可以把漏极理解为一条道路的出口，"
                    "电子通过沟道向漏极方向运动。",
                    None
                )

    st.divider()

    st.subheader("三、三个重要电学量")

    st.write(
        "理解 MOSFET，最重要的是认识下面三个电学量。"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("## 🔵 Vgs")

            st.subheader("栅源电压")

            st.caption("GATE-SOURCE VOLTAGE")

            st.write("控制沟道形成的关键电压。")

            if st.button(
                "了解 Vgs →",
                key="vgs_detail_v31"
            ):

                show_detail(
                    "Vgs（栅源电压）",
                    "Vgs 表示栅极与源极之间的电压差，"
                    "是控制增强型 NMOS 沟道形成的重要参数。",
                    "当 Vgs 不超过阈值电压时，"
                    "理想模型中的 MOSFET 处于截止状态。"
                    "当 Vgs 超过阈值电压时，"
                    "栅极下方形成反型沟道。",
                    "可以把 Vgs 理解为道路的开启控制量。"
                    "电压达到一定程度，道路才会形成。",
                    r"V_{GS}=V_G-V_S"
                )

    with col2:

        with st.container(border=True):

            st.markdown("## 🟢 Vds")

            st.subheader("漏源电压")

            st.caption("DRAIN-SOURCE VOLTAGE")

            st.write("影响漏极电流的端口电压。")

            if st.button(
                "了解 Vds →",
                key="vds_detail_v31"
            ):

                show_detail(
                    "Vds（漏源电压）",
                    "Vds 表示漏极与源极之间的电压差，"
                    "是影响 MOSFET 漏极电流的重要参数。",
                    "当 MOSFET 已经形成沟道时，"
                    "改变 Vds 会影响载流子的运动。"
                    "它还会影响 MOSFET 的工作区域。",
                    "可以把 Vds 理解为推动水流的压力差，"
                    "它影响通道中载流子的运动。",
                    r"V_{DS}=V_D-V_S"
                )

    with col3:

        with st.container(border=True):

            st.markdown("## 🟠 Id")

            st.subheader("漏极电流")

            st.caption("DRAIN CURRENT")

            st.write("反映 MOSFET 的导电情况。")

            if st.button(
                "了解 Id →",
                key="id_detail_v31"
            ):

                show_detail(
                    "Id（漏极电流）",
                    "Id 表示 MOSFET 漏极电流，"
                    "是观察器件导电状态的重要输出量。",
                    "Id 会受到 Vgs 和 Vds 的共同影响。"
                    "在不同工作区域中，"
                    "漏极电流随电压变化的规律也不同。",
                    "可以把 Id 理解为道路中实际通过的车流量。"
                    "通道的状态和驱动力都会影响它。",
                    None
                )


    st.divider()

    st.subheader("四、用一个简单例子理解 MOSFET")

    st.write(
        "可以把 MOSFET 想象成一个由电压控制的水流通道："
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### 🚰 控制开关")

        st.write(
            "Vgs 决定通道是否形成。"
        )

    with col2:

        st.markdown("### 💧 驱动力")

        st.write(
            "Vds 影响载流子的运动。"
        )

    with col3:

        st.markdown("### 🌊 输出结果")

        st.write(
            "Id 表示最终形成的漏极电流。"
        )

    st.info(
        "注意：水流只是帮助理解的类比。"
        "MOSFET 的真实工作过程涉及半导体内部的电场、"
        "载流子和反型沟道。"
    )

    st.divider()

    st.subheader("五、MOSFET 在生活中的应用")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("### 💻 微处理器")

            st.write(
                "CPU 和 GPU 内部包含大量 MOSFET，"
                "通过晶体管的开关状态实现逻辑运算。"
            )

    with col2:

        with st.container(border=True):

            st.markdown("### 💾 存储芯片")

            st.write(
                "MOSFET 是多种半导体存储电路的重要基础器件。"
            )

    with col3:

        with st.container(border=True):

            st.markdown("### 🔋 电源管理")

            st.write(
                "MOSFET 可用于电源开关、"
                "电压转换和功率控制。"
            )

    st.success(
        "本模块学习完成！接下来可以进入「02 工作原理」，"
        "进一步了解 MOSFET 的沟道形成与三个工作区域。"
    )


# ============================================================
# 页面 02：工作原理
# ============================================================


elif selected_page == "02 工作原理":

    st.header("🔬 MOSFET 工作原理")

    st.write(
        "从沟道形成到电流变化，通过三个互动实验，"
        "亲自探索 MOSFET 是如何工作的。"
    )

    st.info(
        "本页面以增强型 NMOS 理想长沟道模型为基础。"
        "你可以改变电压，观察器件状态和漏极电流的变化。"
    )

    # ========================================================
    # 实验一：沟道如何形成
    # ========================================================

    st.divider()

    st.subheader("一、沟道是如何形成的？")

    st.write(
        "首先尝试改变栅源电压 Vgs。"
        "观察栅极下方的沟道如何从未形成逐渐变为形成。"
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        principle_vgs = st.slider(
            "调节栅源电压 Vgs (V)",
            min_value=0.0,
            max_value=5.0,
            value=0.5,
            step=0.05,
            key="principle_vgs_new_v31"
        )

        st.metric(
            "当前 Vgs",
            f"{principle_vgs:.2f} V"
        )

        st.markdown("**阈值电压 Vth**")

        st.metric(
            "本实验设定值",
            "1.00 V"
        )

        if principle_vgs <= VTH:

            st.warning(
                "当前处于截止状态"
            )

            st.write(
                "栅源电压还没有超过阈值电压，"
                "栅极下方尚未形成明显的反型沟道。"
                "理想模型中漏极电流为零。"
            )

        else:

            st.success(
                "反型沟道已经形成"
            )

            st.write(
                "栅源电压超过阈值电压，"
                "栅极下方形成反型沟道，"
                "源极与漏极之间具备了导电条件。"
            )

    with col2:

        st.markdown("#### 沟道结构实时示意")

        channel_fig = draw_mosfet_structure(
            principle_vgs,
            0.5
        )

        st.pyplot(channel_fig)

        plt.close(channel_fig)

    st.caption(
        "观察重点：当 Vgs 从低于阈值电压逐渐增大到超过阈值电压时，"
        "沟道结构示意会发生变化。"
    )

    # ========================================================
    # 实验二：三个工作区域
    # ========================================================

    st.divider()

    st.subheader("二、MOSFET 的三个工作区域")

    st.write(
        "沟道形成之后，继续改变漏源电压 Vds，"
        "你会发现 MOSFET 还会表现出不同的工作状态。"
    )

    region_col1, region_col2, region_col3 = st.columns(3)

    with region_col1:

        with st.container(border=True):

            st.markdown("### ① 截止区")

            st.latex(
                r"V_{GS}\leq V_{th}"
            )

            st.write(
                "没有形成明显的反型沟道，"
                "理想漏极电流为零。"
            )

    with region_col2:

        with st.container(border=True):

            st.markdown("### ② 线性区")

            st.latex(
                r"V_{DS}<V_{GS}-V_{th}"
            )

            st.write(
                "沟道已经形成，"
                "漏极电流随漏源电压变化。"
            )

    with region_col3:

        with st.container(border=True):

            st.markdown("### ③ 饱和区")

            st.latex(
                r"V_{DS}\geq V_{GS}-V_{th}"
            )

            st.write(
                "漏端附近发生夹断，"
                "理想模型中漏极电流基本保持稳定。"
            )

    st.divider()

    st.markdown("#### 🧪 亲自改变电压，观察工作区域")

    col1, col2 = st.columns(2)

    with col1:

        region_vgs = st.slider(
            "栅源电压 Vgs (V)",
            min_value=0.0,
            max_value=5.0,
            value=2.5,
            step=0.05,
            key="region_vgs_new_v31"
        )

    with col2:

        region_vds = st.slider(
            "漏源电压 Vds (V)",
            min_value=0.0,
            max_value=5.0,
            value=1.0,
            step=0.05,
            key="region_vds_new_v31"
        )

    current_region = determine_region(
        region_vgs,
        region_vds
    )

    current_id = calculate_current(
        region_vgs,
        region_vds
    ) * 1000

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "当前工作区域",
            current_region
        )

    with col2:

        st.metric(
            "过驱动电压 Vov",
            f"{region_vgs - VTH:.2f} V"
        )

    with col3:

        st.metric(
            "理论漏极电流 Id",
            f"{current_id:.4f} mA"
        )

    if current_region == "截止区":

        st.warning(
            explain_region(current_region)
        )

    elif current_region == "线性区":

        st.info(
            explain_region(current_region)
        )

    else:

        st.success(
            explain_region(current_region)
        )

    st.markdown("#### 对应的内部沟道结构")

    region_fig = draw_mosfet_structure(
        region_vgs,
        region_vds
    )

    st.pyplot(region_fig)

    plt.close(region_fig)

    # ========================================================
    # 实验三：为什么漏极电流会变化
    # ========================================================

    st.divider()

    st.subheader("三、为什么漏极电流会发生变化？")

    st.write(
        "现在我们通过曲线观察 Vgs、Vds 和 Id 之间的关系。"
        "曲线越直观，你就越容易理解 MOSFET 的电学特性。"
    )

    st.markdown("#### 实验 A：固定 Vgs，改变 Vds")

    curve_vgs = st.slider(
        "选择固定的栅源电压 Vgs (V)",
        min_value=0.0,
        max_value=5.0,
        value=3.0,
        step=0.1,
        key="curve_vgs_principle_v31"
    )

    Vds_scan = np.linspace(0, 5, 101)

    Id_scan = np.array([
        calculate_current(curve_vgs, v) * 1000
        for v in Vds_scan
    ])

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.plot(
        Vds_scan,
        Id_scan,
        linewidth=2.5,
        label=f"Vgs = {curve_vgs:.1f} V"
    )

    # 标记当前饱和边界

    boundary = max(curve_vgs - VTH, 0)

    if curve_vgs > VTH:

        ax.axvline(
            boundary,
            linestyle="--",
            alpha=0.7,
            label="线性区与饱和区边界"
        )

    ax.set_xlabel("Vds (V)")

    ax.set_ylabel("Id (mA)")

    ax.set_title(
        "漏极电流 Id 与漏源电压 Vds 的关系"
    )

    ax.grid(alpha=0.3)

    ax.legend()

    st.pyplot(fig)

    plt.close(fig)

    if curve_vgs <= VTH:

        st.warning(
            "当前 Vgs 没有超过阈值电压，"
            "因此理想模型中漏极电流始终为零。"
        )

    else:

        st.info(
            f"当 Vgs = {curve_vgs:.1f} V 时，"
            f"理论边界 Vds = {boundary:.2f} V。"
            "边界之前属于线性区，之后进入饱和区。"
        )

    st.markdown("#### 实验 B：固定 Vds，改变 Vgs")

    curve_vds = st.slider(
        "选择固定的漏源电压 Vds (V)",
        min_value=0.0,
        max_value=5.0,
        value=2.0,
        step=0.1,
        key="curve_vds_principle_v31"
    )

    Vgs_scan = np.linspace(0, 5, 101)

    Id_vgs = np.array([
        calculate_current(v, curve_vds) * 1000
        for v in Vgs_scan
    ])

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))

    ax2.plot(
        Vgs_scan,
        Id_vgs,
        linewidth=2.5,
        label=f"Vds = {curve_vds:.1f} V"
    )

    ax2.axvline(
        VTH,
        linestyle="--",
        alpha=0.7,
        label="阈值电压 Vth"
    )

    ax2.set_xlabel("Vgs (V)")

    ax2.set_ylabel("Id (mA)")

    ax2.set_title(
        "漏极电流 Id 与栅源电压 Vgs 的关系"
    )

    ax2.grid(alpha=0.3)

    ax2.legend()

    st.pyplot(fig2)

    plt.close(fig2)

    st.info(
        "观察重点：在理想模型中，"
        "Vgs 超过阈值电压后，"
        "漏极电流会随过驱动电压增大而增加。"
    )

    # ========================================================
    # 本页学习总结
    # ========================================================

    st.divider()

    st.subheader("🎓 本节学习总结")

    st.success("""
    通过本节的互动实验，你应该理解：

    1. Vgs 决定增强型 NMOS 的反型沟道是否形成。
    2. Vds 会影响 MOSFET 的工作区域。
    3. MOSFET 具有截止区、线性区和饱和区。
    4. 漏极电流 Id 会随着 Vgs 和 Vds 的变化而变化。

    下一步，你可以进入「03 交互式虚拟实验」，
    自己设计实验任务，进一步探索 MOSFET。
    """)



# ============================================================
# 页面 03：交互式虚拟实验
# ============================================================

elif selected_page == "03 交互式虚拟实验":

    st.header("🧪 MOSFET 交互式虚拟实验")

    st.write(
        "通过调节栅源电压和漏源电压，"
        "观察 MOSFET 内部沟道、工作区域和漏极电流的变化。"
    )

    st.info(
        "你可以自由探索，也可以按照实验任务逐步学习。"
    )

    # 初始化实验状态

    if "task_selection_v31" not in st.session_state:

        st.session_state["task_selection_v31"] = (
            "实验01：进入截止区"
        )

    if "experiment_vgs_v31" not in st.session_state:

        st.session_state["experiment_vgs_v31"] = 0.5

    if "experiment_vds_v31" not in st.session_state:

        st.session_state["experiment_vds_v31"] = 1.5

    st.divider()

    experiment_mode = st.radio(
        "选择实验模式",
        ["自由探索模式", "任务引导模式"],
        horizontal=True,
        key="experiment_mode_v31"
    )

    tasks = {

        "实验01：进入截止区": "截止区",

        "实验02：进入线性区": "线性区",

        "实验03：进入饱和区": "饱和区"

    }

    if experiment_mode == "任务引导模式":

        st.subheader("🎯 实验任务")

        st.write(
            "选择一个实验目标，系统会自动设置推荐参数。"
            "你也可以继续调整电压，观察不同结果。"
        )

        selected_task = st.selectbox(
            "选择实验任务",
            list(tasks.keys()),
            key="task_selection_v31",
            on_change=set_task_parameters
        )

        target_region = tasks[selected_task]

        st.info(
            f"本次实验目标：让 MOSFET 进入{target_region}"
        )

        # 切换任务时设置对应的推荐电压

        if st.session_state.get(
            "last_task_mode_v31"
        ) != selected_task:

            presets = {

                "实验01：进入截止区": (0.5, 1.5),

                "实验02：进入线性区": (3.0, 1.0),

                "实验03：进入饱和区": (3.0, 3.0)

            }

            st.session_state["experiment_vgs_v31"] = (
                presets[selected_task][0]
            )

            st.session_state["experiment_vds_v31"] = (
                presets[selected_task][1]
            )

            st.session_state["last_task_mode_v31"] = selected_task

    else:

        target_region = None

        st.subheader("🔍 自由探索")

        st.write(
            "没有固定实验目标。"
            "你可以自由改变电压，探索 MOSFET 的工作规律。"
        )

    # 设置实验参数

    st.divider()

    st.subheader("一、设置实验参数")

    col1, col2 = st.columns(2)

    with col1:

        Vgs = st.slider(
            "Vgs 栅源电压 (V)",
            min_value=0.0,
            max_value=5.0,
            step=0.05,
            key="experiment_vgs_v31"
        )

    with col2:

        Vds = st.slider(
            "Vds 漏源电压 (V)",
            min_value=0.0,
            max_value=5.0,
            step=0.05,
            key="experiment_vds_v31"
        )

    # 计算当前状态

    region = determine_region(Vgs, Vds)

    Vov = Vgs - VTH

    Id = calculate_current(Vgs, Vds) * 1000

    st.divider()

    st.subheader("二、当前实验结果")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "MOSFET 工作区域",
            region
        )

    with col2:

        st.metric(
            "过驱动电压 Vov",
            f"{Vov:.2f} V"
        )

    with col3:

        st.metric(
            "理论漏极电流 Id",
            f"{Id:.4f} mA"
        )

    
    # 实时实验指导 V3.2

    st.markdown("### 🧑‍🏫 实时实验指导")

    if region == "截止区":

        st.warning(
            "当前状态：截止区\n\n"
            + explain_region(region)
        )

        st.write(
            "💡 实验建议：逐渐增加 Vgs，"
            "观察它超过阈值电压 1.0 V 后，"
            "MOSFET 如何开始导通。"
        )

    elif region == "线性区":

        st.info(
            "当前状态：线性区\n\n"
            + explain_region(region)
        )

        st.write(
            "💡 实验建议：保持 Vgs 不变，"
            "逐渐增加 Vds，观察漏极电流 Id "
            "如何变化，以及何时进入饱和区。"
        )

    else:

        st.success(
            "当前状态：饱和区\n\n"
            + explain_region(region)
        )

        st.write(
            "💡 实验建议：保持 Vgs 不变，"
            "继续改变 Vds，观察理想模型中"
            "漏极电流基本保持稳定的现象。"
        )


    # 动态内部结构图

    st.divider()

    st.subheader("三、MOSFET 内部结构动态示意")

    st.write(
        "示意图会根据当前电压和工作区域自动变化。"
    )

    structure_fig = draw_mosfet_structure(
        Vgs, Vds
    )

    st.pyplot(structure_fig)

    plt.close(structure_fig)

    # 任务完成情况：无论使用哪种模式，都保留第四部分标题，避免序号跳号

    st.divider()

    st.subheader("四、实验任务完成情况")

    if experiment_mode == "任务引导模式":

        if region == target_region:

            st.success(
                f"🎉 实验成功！你已经让 MOSFET 进入{target_region}。"
            )

            st.write(
                "知识点：" + explain_region(region)
            )

        else:

            st.warning(
                f"当前处于{region}，"
                f"还没有达到{target_region}的实验目标。"
                "请继续调整 Vgs 和 Vds。"
            )

    else:

        st.info(
            "当前为自由探索模式，没有指定实验目标。"
            "如果希望查看任务完成情况，请切换到上方的「任务引导模式」。"
        )

    # ========================================================
    # V3.2 实验参数对比记录
    # ========================================================

    st.divider()

    st.subheader("五、实验前后对比")

    st.write(
        "保存两组不同电压条件下的实验结果，"
        "对比 MOSFET 工作区域和理论漏极电流的变化。"
    )

    # 使用新的状态名称，避免与旧版实验 A / 实验 B 记录混淆
    if "comparison_records_v32_v2" not in st.session_state:
        st.session_state["comparison_records_v32_v2"] = []

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "📌 保存为对比记录 1",
            key="save_compare_1_v32",
            use_container_width=True
        ):
            record = {
                "名称": "对比记录 1",
                "Vgs": float(Vgs),
                "Vds": float(Vds),
                "工作区域": region,
                "Id": float(Id)
            }

            records = st.session_state["comparison_records_v32_v2"]
            records = [r for r in records if r["名称"] != "对比记录 1"]
            records.append(record)
            st.session_state["comparison_records_v32_v2"] = records

            st.success("对比记录 1 保存成功！")

    with col2:
        if st.button(
            "📌 保存为对比记录 2",
            key="save_compare_2_v32",
            use_container_width=True
        ):
            record = {
                "名称": "对比记录 2",
                "Vgs": float(Vgs),
                "Vds": float(Vds),
                "工作区域": region,
                "Id": float(Id)
            }

            records = st.session_state["comparison_records_v32_v2"]
            records = [r for r in records if r["名称"] != "对比记录 2"]
            records.append(record)
            st.session_state["comparison_records_v32_v2"] = records

            st.success("对比记录 2 保存成功！")

    # 展示两组实验参数
    records = st.session_state["comparison_records_v32_v2"]

    if len(records) == 2:
        record_1 = next(r for r in records if r["名称"] == "对比记录 1")
        record_2 = next(r for r in records if r["名称"] == "对比记录 2")

        st.markdown("#### 📊 两组实验结果")

        comparison_data = {
            "实验参数": [
                "Vgs (V)",
                "Vds (V)",
                "工作区域",
                "理论 Id (mA)"
            ],
            "对比记录 1": [
                record_1["Vgs"],
                record_1["Vds"],
                record_1["工作区域"],
                record_1["Id"]
            ],
            "对比记录 2": [
                record_2["Vgs"],
                record_2["Vds"],
                record_2["工作区域"],
                record_2["Id"]
            ]
        }

        st.dataframe(
            comparison_data,
            use_container_width=True,
            hide_index=True
        )

        # 对比两组漏极电流
        fig_compare, ax_compare = plt.subplots(figsize=(7, 4))

        ax_compare.bar(
            ["对比记录 1", "对比记录 2"],
            [record_1["Id"], record_2["Id"]],
            width=0.5
        )

        ax_compare.set_ylabel("Drain Current Id (mA)")
        ax_compare.set_title("Comparison of MOSFET Drain Current")
        ax_compare.grid(axis="y", alpha=0.25)

        st.pyplot(fig_compare)
        plt.close(fig_compare)

        # 自动解读对比结果
        st.markdown("#### 💡 实验结果解读")

        current_difference = record_2["Id"] - record_1["Id"]

        st.write(
            f"对比记录 2 相比对比记录 1，"
            f"漏极电流变化了 {current_difference:+.4f} mA。"
        )

        if record_1["Vgs"] != record_2["Vgs"]:
            st.write(
                "两组实验的栅源电压不同，"
                "可以观察 Vgs 变化对漏极电流的影响。"
            )

        if record_1["Vds"] != record_2["Vds"]:
            st.write(
                "两组实验的漏源电压不同，"
                "可以观察 Vds 变化对漏极电流的影响。"
            )

        if (
            record_1["Vgs"] == record_2["Vgs"]
            and record_1["Vds"] == record_2["Vds"]
        ):
            st.info(
                "两组实验参数完全相同，因此理论电流也相同。"
            )

    else:
        st.info(
            "请分别保存「对比记录 1」和「对比记录 2」，"
            "系统就会自动生成参数表格、电流对比图和结果解读。"
        )

    if st.button(
        "🔄 重置对比记录",
        key="reset_comparison_v32_v2"
    ):
        st.session_state["comparison_records_v32_v2"] = []
        st.rerun()


    # 输出特性曲线

    st.divider()

    st.subheader("六、MOSFET 输出特性曲线")

    st.write(
        "选择不同的栅源电压，"
        "观察漏极电流随漏源电压的变化。"
    )

    curve_vgs = st.multiselect(
        "选择需要显示的 Vgs 电压",
        [1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
        default=[2.0, 3.0, 4.0],
        key="curve_selection_v31"
    )

    Vds_values = np.linspace(0, 5, 101)

    fig, ax = plt.subplots(figsize=(9, 5))

    for voltage in curve_vgs:

        currents = [

            calculate_current(voltage, v) * 1000

            for v in Vds_values

        ]

        ax.plot(
            Vds_values,
            currents,
            linewidth=2,
            label=f"Vgs = {voltage} V"
        )

    ax.set_xlabel("Vds (V)")

    ax.set_ylabel("Id (mA)")

    ax.set_title("MOSFET Output Characteristics")

    ax.grid(alpha=0.3)

    if curve_vgs:

        ax.legend()

        st.pyplot(fig)

    else:

        st.info(
            "请至少选择一个 Vgs 电压。"
        )

    plt.close(fig)

# ============================================================
# 页面 04：AI 智能实验中心
# ============================================================

elif selected_page == "04 AI 智能实验中心":

    st.header("🤖 AI 智能实验中心")

    st.write(
        "在这一模块中，你将体验机器学习如何从 MOSFET 数据中"
        "学习电压与漏极电流之间的关系，"
        "并对新的输入进行预测。"
    )

    st.divider()

    st.subheader("本项目采用的 AI 技术：随机森林回归")

    st.write(
        "随机森林是一种集成学习算法。"
        "它会训练多棵决策树，再综合多棵树的预测结果，"
        "得到最终回归预测。"
    )

    st.info(
        "本项目的输入是 Vgs 和 Vds，输出是预测的漏极电流 Id。"
        "模型使用理想 MOSFET 公式生成的模拟数据进行训练。"
    )

    # 加载模型

    with st.spinner("正在准备训练数据并训练随机森林模型……"):

        model, mae, r2, X_test, y_test, predictions = train_ai_model()

    st.success(
        "随机森林模型已训练并加载，可以开始体验。"
    )

    st.divider()

    st.subheader("一、AI 模型如何工作？")

    flow1, flow2, flow3, flow4 = st.columns(4)

    with flow1:

        st.markdown("### ① 数据")

        st.write(
            "生成多组 Vgs、Vds 和理论 Id 数据。"
        )

    with flow2:

        st.markdown("### ② 学习")

        st.write(
            "随机森林从样本中学习输入与输出之间的关系。"
        )

    with flow3:

        st.markdown("### ③ 输入")

        st.write(
            "用户输入一组新的 Vgs 和 Vds。"
        )

    with flow4:

        st.markdown("### ④ 预测")

        st.write(
            "模型输出预测的漏极电流。"
        )

    st.divider()

    st.subheader("二、亲自体验 AI 预测")

    st.write(
        "拖动下面的滑块改变电压，然后点击预测按钮。"
        "你可以观察 AI 模型如何根据输入给出结果。"
    )

    col1, col2 = st.columns(2)

    with col1:

        ai_vgs = st.slider(
            "AI 输入：Vgs 栅源电压 (V)",
            0.0, 5.0, 2.5, 0.05,
            key="ai_vgs_v31"
        )

    with col2:

        ai_vds = st.slider(
            "AI 输入：Vds 漏源电压 (V)",
            0.0, 5.0, 1.5, 0.05,
            key="ai_vds_v31"
        )

    ai_region = determine_region(
        ai_vgs, ai_vds
    )

    st.metric(
        "根据理论条件判断的工作区域",
        ai_region
    )

    st.info(
        explain_region(ai_region)
    )

    if st.button(
        "⚡ 开始 AI 预测",
        key="run_ai_prediction_v31"
    ):

        ai_prediction = float(
            model.predict(
                np.array([[ai_vgs, ai_vds]])
            )[0]
        )

        theoretical_value = calculate_current(
            ai_vgs, ai_vds
        )

        st.session_state["last_ai_prediction_v31"] = {

            "vgs": ai_vgs,

            "vds": ai_vds,

            "prediction": ai_prediction,

            "theory": theoretical_value,

            "region": ai_region

        }

    # 第三部分固定显示，避免用户尚未点击预测时出现“二”直接跳到“四”
    st.divider()
    st.subheader("三、AI 预测结果")

    if "last_ai_prediction_v31" in st.session_state:

        result = st.session_state["last_ai_prediction_v31"]

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "随机森林预测 Id",
                f"{result['prediction'] * 1000:.4f} mA"
            )

        with col2:

            st.metric(
                "理论模型 Id（参考）",
                f"{result['theory'] * 1000:.4f} mA"
            )

        st.caption(
            f"本次预测输入：Vgs = {result['vgs']:.2f} V，"
            f"Vds = {result['vds']:.2f} V；"
            f"理论工作区域为{result['region']}。"
        )

        st.write(
            "理解这个结果：随机森林不是直接把公式抄一遍，"
            "而是先从许多训练样本中学习数据规律，"
            "再对这组新输入进行预测。"
        )

    else:

        st.info(
            "你还没有点击“开始 AI 预测”。设置好 Vgs 和 Vds 后，"
            "点击上方按钮，这里就会显示随机森林的预测结果。"
        )

    st.divider()

    st.subheader("四、模型从哪些输入信息中学习？")

    importance = model.feature_importances_

    fig, ax = plt.subplots(figsize=(7, 3.5))

    ax.bar(
        ["Vgs 栅源电压", "Vds 漏源电压"],
        importance
    )

    ax.set_ylabel("Feature importance")

    ax.set_title("随机森林特征重要性")

    ax.set_ylim(0, 1)

    ax.grid(axis="y", alpha=0.25)

    st.pyplot(fig)

    plt.close(fig)

    # ========================================================
    # 五、实验记录本
    # ========================================================

    st.divider()

    st.subheader("📒 五、我的 MOSFET 实验记录本")

    st.write(
        "在完成实验后，你可以保存当前实验参数，"
        "记录自己的观察和发现，并导出实验数据。"
    )

    # 初始化实验记录列表

    if "experiment_records_v31" not in st.session_state:

        st.session_state["experiment_records_v31"] = []

    # 根据 AI 页面当前输入的电压参数给出解释
    record_vgs = ai_vgs
    record_vds = ai_vds
    region = determine_region(record_vgs, record_vds)
    Vov = record_vgs - VTH
    Id = calculate_current(record_vgs, record_vds) * 1000

    st.markdown("#### 🔍 当前实验现象解读")

    if region == "截止区":
        st.info(
            "当前 Vgs 尚未超过阈值电压。"
            "MOSFET 没有形成有效反型沟道，"
            "因此理想漏极电流为零。"
        )
    elif region == "线性区":
        st.info(
            "当前 MOSFET 已经形成反型沟道，"
            "但尚未达到饱和边界。"
            "继续增加 Vds，漏极电流会随之增加。"
        )
    else:
        st.info(
            "当前 MOSFET 已经进入饱和区。"
            "漏端附近发生夹断，"
            "理想模型中的漏极电流基本保持稳定。"
        )

    # 填写实验观察
    st.markdown("#### ✍️ 写下你的实验发现")

    experiment_note = st.text_area(
        "这次实验你观察到了什么？有什么发现？",
        placeholder="例如：当我增加 Vgs 时，发现 MOSFET 从截止区进入了导通状态……",
        height=110,
        key="experiment_note_v31"
    )

    # 保存实验记录
    if st.button(
        "📌 保存本次实验记录",
        key="save_experiment_v31",
        use_container_width=True
    ):
        new_record = {
            "实验时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Vgs (V)": round(float(record_vgs), 3),
            "Vds (V)": round(float(record_vds), 3),
            "工作区域": region,
            "过驱动电压 Vov (V)": round(float(Vov), 3),
            "理论漏极电流 Id (mA)": round(float(Id), 6),
            "个人实验发现": experiment_note
        }

        st.session_state["experiment_records_v31"].append(new_record)
        st.success("实验记录保存成功！")

    # 展示历史实验记录
    st.markdown("#### 📚 我的历史实验")
    records = st.session_state["experiment_records_v31"]

    if records:
        st.write(f"你已经完成了 {len(records)} 次实验记录。")
        st.dataframe(records, use_container_width=True)

        # 生成 CSV 文件
        csv_buffer = io.StringIO(newline="")
        fieldnames = list(records[0].keys())
        writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
        csv_data = csv_buffer.getvalue().encode("utf-8-sig")

        st.download_button(
            label="📥 导出我的实验记录（CSV）",
            data=csv_data,
            file_name="MOSFET_实验记录.csv",
            mime="text/csv",
            key="download_experiment_v31",
            use_container_width=True
        )

        if st.button(
            "🗑️ 清空实验记录",
            key="clear_experiment_v31"
        ):
            st.session_state["experiment_records_v31"] = []
            st.rerun()
    else:
        st.info(
            "目前还没有实验记录。"
            "完成一次实验后，点击上方的保存按钮即可记录。"
        )

    st.caption(
        "特征重要性反映模型在训练过程中对不同输入特征的依赖程度，"
        "不等同于物理因果关系。"
    )

    with st.expander("查看模型训练情况（拓展信息）"):
        st.write(
            "训练样本数量：3000 组"
            "（其中 80% 用于训练，20% 用于测试）"
        )
        st.write(
            f"测试集平均绝对误差 MAE：{mae * 1000:.6f} mA"
        )
        st.write(
            f"测试集决定系数 R²：{r2:.6f}"
        )
        st.caption(
            "这些指标用于辅助了解模型表现。"
            "由于训练数据来自理想公式，"
            "它们不能证明模型对真实器件具有同等预测能力。"
        )


# 页面 05：知识拓展与实验课堂
# ===========================================================
elif selected_page == "05 知识拓展与实验课堂":

    st.header("🎓 知识拓展与实验课堂")

    st.write(
        "通过知识拓展和互动测试，巩固 MOSFET 的基础知识。"
    )

    st.divider()

    st.subheader("知识拓展：CMOS 是什么？")

    st.write(
        "CMOS 是互补金属氧化物半导体技术。"
        "它通常将 NMOS 和 PMOS 互补组合，"
        "广泛应用于数字集成电路。"
    )

    st.subheader("MOSFET 在现代芯片中的应用")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("#### 逻辑电路")

        st.write(
            "NMOS 和 PMOS 可以组合形成 CMOS 逻辑门，"
            "实现数字信号处理。"
        )

    with col2:

        st.markdown("#### 存储电路")

        st.write(
            "MOSFET 是多种存储器电路的重要组成部分。"
        )

    st.divider()

    st.subheader("知识自测")

    answer1 = st.radio(
        "问题1：MOSFET 主要通过什么控制漏极电流？",
        [
            "A. 栅极电压",
            "B. 芯片颜色",
            "C. 环境温度"
        ],
        key="quiz_question1_v31"
    )

    answer2 = st.radio(
        "问题2：当 Vgs 不超过阈值电压时，理想 NMOS 处于什么区域？",
        [
            "A. 饱和区",
            "B. 截止区",
            "C. 线性区"
        ],
        key="quiz_question2_v31"
    )

    answer3 = st.radio(
        "问题3：本项目使用什么机器学习算法？",
        [
            "A. K-means",
            "B. 决策树分类",
            "C. 随机森林回归"
        ],
        key="quiz_question3_v31"
    )

    if st.button(
        "提交答案",
        key="quiz_submit_v31"
    ):

        score = 0

        if answer1.startswith("A"):
            score += 1

        if answer2.startswith("B"):
            score += 1

        if answer3.startswith("C"):
            score += 1

        st.session_state["quiz_score_v31"] = score

    if "quiz_score_v31" in st.session_state:

        score = st.session_state["quiz_score_v31"]

        st.metric(
            "答题成绩",
            f"{score}/3"
        )

        if score == 3:

            st.success(
                "全部答对！你已经掌握了基础知识。"
            )

        elif score == 2:

            st.info(
                "不错！建议再复习一下错误的知识点。"
            )

        else:

            st.warning(
                "建议重新学习前面的知识，再来挑战一次。"
            )

    st.divider()

    st.subheader("本项目学习目标")

    st.success("""
    通过本实验室，你将逐步理解：

    1. MOSFET 的基本结构与电学参数。
    2. MOSFET 的工作区域与沟道形成。
    3. 电压变化对漏极电流的影响。
    4. 随机森林机器学习算法的基本应用。
    """)


# ============================================================
# 8. 网页统一底部
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        color:#8795A8;
        line-height:2;
    ">
        <b>MOSFET AI LAB V3.2</b><br>
        智能半导体教学与仿真实验室<br>
        Python · Streamlit · NumPy · Matplotlib · Scikit-learn<br>
        教学仿真模型，仅用于学习与演示
    </div>
    """,
    unsafe_allow_html=True
)
