import csv, json, statistics as st
from pathlib import Path
from html import escape
from collections import defaultdict

p = Path(__file__).resolve().parents[1] / "runs/ablation_holdout30"


def read(name):
    return list(csv.DictReader((p / name).open(encoding="utf-8-sig")))


def avg(rows, k):
    return st.mean(float(r[k]) for r in rows)


def sd(rows, k):
    return st.stdev(float(r[k]) for r in rows)


def agg(rows, g):
    return [r for r in rows if r["group"] == g]


def latex(s):
    return (
        str(s)
        .replace("%", r"\%")
        .replace("×", r"$\times$")
        .replace("±", r"$\pm$")
        .replace("≥", r"$\geq$")
    )


tex = []
ht = []


def section(s):
    tex.append(r"\subsection*{" + latex(s) + "}")
    ht.append("<h2>" + escape(s) + "</h2>")


def para(s):
    tex.append(latex(s) + "\n")
    ht.append("<p>" + escape(s) + "</p>")


def table(title, headers, rows):
    tex.extend(
        [
            r"\begin{table}[htbp]\centering\small",
            r"\caption{" + latex(title) + "}",
            r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
            r"\hline",
            " & ".join(map(latex, headers)) + r" \\ \hline",
        ]
    )
    ht.append(
        "<table><caption>"
        + escape(title)
        + "</caption><thead><tr>"
        + "".join("<th>" + escape(s) + "</th>" for s in headers)
        + "</tr></thead><tbody>"
    )
    for row in rows:
        tex.append(" & ".join(map(latex, row)) + r" \\")
        ht.append(
            "<tr>" + "".join("<td>" + escape(str(s)) + "</td>" for s in row) + "</tr>"
        )
    tex.extend([r"\hline\end{tabular}\end{table}"])
    ht.append("</tbody></table>")


a, b = read("original90_summary.csv"), read("holdout30_summary.csv")
old, new = agg(a, "ALL"), agg(b, "ALL")
names = {
    "original100": "原生成器 100×100",
    "loops60": "多回环 60×60",
    "original50": "原生成器 50×50",
}


def row(r):
    return [
        r["seed"],
        r["full_success"] + "/" + r["maps"],
        r["unit_success"] + "/" + r["maps"],
        r["wins"] + "/" + r["pairs"],
        f"{float(r['delta_early']):+.1f}",
        f"{float(r['delta_late']):+.1f}",
        f"{float(r['saving_pct']):.2f}%",
    ]


headers = [
    "训练种子",
    "完整成功",
    "去加权成功",
    "完整更短/配对",
    "前段差",
    "后段差",
    "路径缩短率",
]
section("优势加权对探索效率的影响")
para(
    "为检验优势加权对高层观测位置选择的贡献，我们比较完整隐式 Q 学习（IQL）与去加权 IQL。完整模型以 min{exp(3A), 100} 加权训练样本的动作负对数似然，其中 A 为目标双 Q 的较小值减去状态价值。对照模型将该权重固定为 1，保留双 Q、价值网络及其更新。每一对模型采用相同的训练种子、策略初始化、离线数据、采样顺序和优化预算。以 80 张训练地图上的 8888 条高层转移进行 4000 次更新，批量大小为 64，Adam 学习率为 0.0003，使用最后一次更新的权重。三个训练种子为 20261018、20261019 和 20261020。"
)
para(
    "执行时，两个模型都从相同规则生成的安全候选位置中选点，由公共 A* 执行器移动。有效成功要求可达自由区域的观测覆盖率至少为 99%，且到达终点。对同一训练种子、同一地图、两个模型均成功的配对，先计算完整模型路程与去加权模型路程之比，再以 1 减去地图间平均比值，得到路径缩短率。所有回合均计入成功率分母。三个训练种子的平均值等权计算，文中 ± 表示种子间样本标准差。"
)
section("原测试集上的分阶段消融")
para(
    "原测试集包含 90 张地图，覆盖同尺寸新布局、未见尺寸和新结构。对 270 组配对，从保存轨迹中定位首次观测到 90% 可达自由区域的时刻，将累计路程分为达到该阈值前、后两段。表中路程差的单位为格，计算方向为完整模型减去去加权模型。后段同时包含剩余区域探索和到达终点的移动。原训练种子的去加权策略经 4000 次更新后与归档 BC 的全部策略参数逐元素相同，且使用相同推理规则，因此该种子在原测试集上的去加权轨迹复用归档 BC 轨迹。"
)
table("原 90 张地图上的同图配对与分阶段路程差", headers, [row(r) for r in old])
early, late = -avg(old, "delta_early"), -avg(old, "delta_late")
para(
    f'两种模型在三个种子上均完成全部 90 张地图。完整 IQL 的平均路径缩短率为 {avg(old,"saving_pct"):.2f}% ± {sd(old,"saving_pct"):.2f} 个百分点。按三个种子等权计算，完整模型平均每图在前段少走 {early:.1f} 格，在后段少走 {late:.1f} 格；约 {100*early/(early+late):.1f}% 的绝对路程节省出现在首次达到 90% 覆盖前。该占比按绝对路程计算，长路线对其影响较大。'
)
section("冻结权重的独立地图验证")
para(
    "根据原测试集观察到的结果，选择大尺寸外推、多回环和种子间收益方向曾变化的中间尺寸三个场景开展定向复验。评测前固定生成规则、起终点、几何有效性与去重规则、步数预算和六份检查点。原生成器 100×100、60×60 多回环、原生成器 50×50 分别使用地图种子 51001–51010、52001–52010、53001–53010，每组 10 张；与原训练、验证和测试地图核对种子及几何哈希。全部预定地图通过几何检查。100×100 每回合限 10000 步，其他场景限 5000 步。对冻结的六个策略在每张图上各执行一次，共 180 回合。"
)
table("独立 30 张地图上的同图配对与分阶段路程差", headers, [row(r) for r in new])
rows = []
for g, lab in names.items():
    rs = sorted(agg(b, g), key=lambda r: r["seed"])
    rows.append(
        [lab]
        + [f"{float(r['saving_pct']):.2f}%" for r in rs]
        + [
            f"{avg(rs,'saving_pct'):.2f}%",
            str(sum(int(r["wins"]) for r in rs))
            + "/"
            + str(sum(int(r["pairs"]) for r in rs)),
        ]
    )
table(
    "独立场景中的路径缩短率及配对胜数",
    ["场景", "20261018", "20261019", "20261020", "均值", "完整更短/配对"],
    rows,
)
para(
    f'在独立地图上，完整 IQL 和去加权 IQL 分别成功 {sum(int(r["full_success"]) for r in new)}/90 和 {sum(int(r["unit_success"]) for r in new)}/90 个回合。共同成功的 {sum(int(r["pairs"]) for r in new)} 组配对中，完整模型有 {sum(int(r["wins"]) for r in new)} 组路径更短；跨训练种子的平均路径缩短率为 {avg(new,"saving_pct"):.2f}% ± {sd(new,"saving_pct"):.2f} 个百分点。该结果描述三个预选场景下对新布局的复验。三个种子重复使用相同的 30 张地图，地图层面的独立样本数为 30。'
)
section("结果解释")
insert = p / "interpretation.txt"
if insert.exists():
    para(insert.read_text().strip())
para(
    "分阶段路程反映收益在运行过程中的分布；单凭该指标不能区分末段差异来自剩余区域选择还是终点导航。两套地图的场景构成不同，整体缩短率应分别解读。"
)
(p / "ablation.tex").write_text(
    "% UTF-8. Include in a Chinese LaTeX document.\n" + "\n".join(tex)
)
(p / "ablation.html").write_text(
    '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>优势加权消融实验</title><style>body{max-width:940px;margin:48px auto;padding:0 18px;font:16px/1.85 system-ui;color:#172e35}h2{margin:2em 0 .4em;line-height:1.3}h2:first-of-type{font-size:2em;margin-top:0}table{width:100%;border-collapse:collapse;margin:25px 0;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:.4em .5em;border-bottom:1px solid #ccd6d5}td:first-child,th:first-child{text-align:left}caption{text-align:left;font-weight:bold;color:#176763}@media print{table,p{break-inside:avoid}}</style>'
    + "".join(ht)
    + "</html>"
)
