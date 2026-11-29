# 外部使用者验证记录

本文件用于记录**非项目作者**按 README 独立安装并运行本项目，作为评分标准 5.1 系统级开源档位最低交付清单中“≥1 位外部使用者验证记录”一项的证明材料。

**两种环境分开验证**：场景 A 在本地电脑（Windows / Mac / Linux 桌面），场景 B 在 AUP Learning Cloud 云端容器。可同一人做两遍，也可两人各做一遍。预期结果已由作者按实际运行填好，验证人只需填写【待填】部分：验证人信息、各步骤的实际结果、遇到的问题、结论、签名。

---

## 验证人

- 姓名：【待填：验证人姓名】
- 身份：【待填：例如 同班同学 / 实验室同学，注明非本项目作者】
- 联系方式（选填）：【待填】

---

## 场景 A：本地运行验证

### A.1 环境信息

- 设备与系统：【待填：例如 Windows 11 笔记本 / macOS / Ubuntu】
- Python 版本：【待填：例如 3.12.6】
- 项目获取方式：【待填：例如 `git clone https://github.com/zml8088/qc-multiagent-demo.git`，或仓库页 Code → Download ZIP】

### A.2 验证步骤

命令均来自 README 第 3 节，按顺序执行。预期结果是作者在 Windows / Python 3.13 实测的输出，环境不同可能有末位小数差异，量级和趋势一致即为正常。

| 序号 | 执行命令 | 预期结果（作者实测） | 实际结果（请填写） |
|---|---|---|---|
| A1 | `pip install -r requirements.txt` | 依赖安装成功，无报错；再跑 `python -c "import cv2, gradio, numpy, matplotlib; print('deps OK')"` 打印 `deps OK` | 【待填：成功 / 报错信息】 |
| A2 | `python selftest.py` | 末行打印 `OK: 优化闭环跑通。`；末段显示 `提示词版本数: 7` | 【待填：末几行输出】 |
| A3 | `python run_experiment.py` | 打印 dev=140 / test=160；【结果】行显示 `漏检=0.000 过杀=0.000 查全=1.000 类型=0.821 分级=0.750 综合=1.000 损失=0`，与 README 表 1 最后一行一致 | 【待填：关键指标或截图】 |
| A4 | `python app.py` | 终端打印 `[demo] 中文字体: ...` 和本地访问地址；浏览器打开 `http://localhost:7860`，页面有三个页签，点抽检能出图 | 【待填：截图或访问地址】 |

> 若 pip 报中文解码错误（`UnicodeDecodeError`）：requirements.txt 已改为纯 ASCII 注释，正常不会遇到；遇到请确认 pip 版本 ≥20。

---

## 场景 B：AUP Learning Cloud 云端验证

### B.1 环境信息

- 平台账号 / 镜像：【待填：例如 bjut_teach_077 / Code Server 或 JupyterLab，CPU 环境】
- Python 版本：【待填：云端 `python -V` 的输出，通常 3.12】
- 项目获取方式：【待填：`git clone https://github.com/zml8088/qc-multiagent-demo.git`，或 Download ZIP 后上传解压】

### B.2 验证步骤

命令均来自 README 第 4 节，按顺序执行。

| 序号 | 执行命令 | 预期结果（作者实测） | 实际结果（请填写） |
|---|---|---|---|
| B1 | 云端终端 `cd ~` 后 `git clone https://github.com/zml8088/qc-multiagent-demo.git` 并 `cd qc-multiagent-demo` | clone 成功，`ls` 能看到 `app.py` / `requirements.txt` | 【待填：成功 / 报错信息】 |
| B2 | `python -m pip install -r requirements.txt` | 依赖装进当前 python；再跑 `python -c "import cv2, gradio, numpy, matplotlib; print('deps OK')"` 打印 `deps OK` | 【待填：成功 / 报错信息】 |
| B3 | `python selftest.py` | 末行打印 `OK: 优化闭环跑通。`；末段 `提示词版本数: 7`（与本地 A2 一致） | 【待填：末几行输出】 |
| B4 | `python run_experiment.py` | 【结果】行 `漏检=0.000 过杀=0.000 类型=0.821 分级=0.750 综合=1.000 损失=0`（与本地 A3、README 表 1 一致） | 【待填：关键指标或截图】 |
| B5 | `QCDEMO_ROOT_PATH=https://tpe.aupcloud.io/user/<用户名>/proxy/7860 python app.py` | 打印 `[demo] 中文字体: ...`、`[i] root_path = https://tpe.aupcloud.io/user/<用户名>/proxy/7860`、`[i] 访问地址：.../`；浏览器打开该地址，三个页签正常、图表中文不是方框 | 【待填：截图或访问地址】 |

> B5 中 `<用户名>` 替换为验证人自己的平台账号；前缀必须和浏览器地址栏一字不差（带 `https://`、不带尾部斜杠）。若页面能打开但组件报 `Unexpected token '<'`，是代理子路径没配对，按 README 4.4.1 用完整 URL 重启即可。

---

## 关于两个脚本数字不一致的说明

`selftest.py` 与 `run_experiment.py` 输出数字不同是**正常的，不是跑错**：前者用 120 件小样本、6 轮优化做快速自检，只要末行 `OK: 优化闭环跑通。` 即通过；后者用 dev 140 / test 160 件、10 轮优化，它输出的才是 README 表 1 的正式数字。两者各自固定可复现，本地与云端结果一致。

## 遇到的问题与解决（选填）

【待填：如无问题可写“无”；如有问题，记录现象与解决方式。README 第 9 节列了高频坑：云端代理子路径 `Unexpected token '<'`、字体缺字（本项目已内置字体兜底）、pip 编码报错、依赖装不上、云端无 unzip 命令，可对照看是否命中】

## 结论

【待填示例，可按实际情况改：本人按 README 独立完成了本地与云端两种环境的安装与运行，各步骤均成功，结果与文档预期一致。】

验证人签名 / 日期：【待填】
