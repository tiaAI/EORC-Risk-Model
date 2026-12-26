# XGBoost-Cox 在线生存风险预测模型（Streamlit 部署包）

本目录是**可直接上传到 GitHub 并部署到 Streamlit Community Cloud** 的完整项目，
对应训练脚本 `xgboost_model.py` 产出的模型 `xgboost-cox-seed3517-fold0`
（seed = 3517，fold = 0，10 个临床与影像组学特征）。

## 目录内容

| 文件 | 说明 |
|---|---|
| `app.py` | Streamlit 主程序：单样本预测、批量 CSV 预测、模型信息三个页签 |
| `requirements.txt` | 依赖（版本与训练环境对齐，xgboost 固定为 2.0.3） |
| `.python-version` | 本地 Python 3.11 参考；云端版本需在部署界面的 Advanced settings 手动选择 |
| `.streamlit/config.toml` | 主题与 headless 配置 |
| `xgboost-cox-seed3517-fold0.json` | 训练好的 XGBoost Booster |
| `scaler_params.npz` | `mean_` / `scale_` / `var_` / `n_samples_seen_`（n = 581） |
| `risk_reference.csv` | 训练折 406 例的风险评分，用于百分位与分布参考 |

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

浏览器访问 `http://localhost:8501`。

## 部署步骤（对应「写好代码 → 放 GitHub → 更新 Streamlit」）

### 第 1 步：上传到 GitHub

**推荐新建独立仓库**（与之前的 `PAS-Risk-Model` 分开，避免覆盖旧 app）：

1. 打开 <https://github.com/new>，仓库名建议 `EORC-Risk-Model`（或按论文命名），
   设为 **Public**，不要勾选初始化 README / .gitignore。
2. 把本目录内**所有文件**（含 `.python-version`、`.streamlit/` 隐藏目录）上传到仓库根目录。
   - 网页方式：仓库页 → `Add file` → `Upload files`，拖拽全部文件后提交。
   - 命令行方式：
     ```bash
     cd EORC-Risk-Model
     git init
     git add -A
     git commit -m "Add XGBoost-Cox online prediction app"
     git branch -M main
     git remote add origin https://github.com/tiaAI/EORC-Risk-Model.git
     git push -u origin main
     ```
3. 确认仓库根目录能看到 `app.py` 和 `requirements.txt`。

### 第 2 步：在 Streamlit Cloud 创建应用

1. 打开 <https://share.streamlit.io/> 并用 GitHub 账号登录。
2. 右上角点击 **Create app** → 在 "Do you already have an app?" 选择
   **Yup, I have an app**。
3. 填写（下拉候选不全时可手动输入，或点 **Paste GitHub URL** 直接粘贴
   `app.py` 的 GitHub 链接）：
   - **Repository**：`tiaAI/EORC-Risk-Model`
   - **Branch**：`main`
   - **Main file path**：`app.py`
   - **App URL / Custom subdomain**（可选但建议）：例如 `eorc-cox-risk`
4. **关键一步**：点击 **Advanced settings** → **Python version** 下拉框选
   **3.11** → **Save**。Community Cloud 默认是 3.12，而 `xgboost==2.0.3`
   没有 3.12 的官方 wheel；仓库内的 `.python-version` 只供本地 pyenv 参考，
   云端以该下拉框为准。
5. 点击 **Deploy**，观察右侧构建日志；首次安装依赖约需几分钟。部署成功后
   公开地址为 `https://eorc-cox-risk.streamlit.app/`（`*.streamlit.app`），
   `share.streamlit.io` 只是管理控制台，不要把它写进论文。

### 第 3 步：后续更新

Streamlit Cloud 会监听 `main` 分支：向 GitHub 推送新的 `app.py` 或模型文件后，
改动会立即反映；依赖文件变更会触发重新安装（数分钟），也可在应用管理页
点击 **Reboot app** 手动刷新。

> 常见问题：构建日志若出现 `xgboost` 安装失败，优先检查 Advanced settings 中
> Python 版本是否为 3.11。免费版应用在长时间无访问后会休眠，审稿人首次打开时
> 需等待数十秒唤醒，属于正常现象。

> 若希望复用旧仓库 `tiaAI/PAS-Risk-Model`：新建一个分支或子目录存放本套文件，
> 在 Streamlit Cloud 新建 app 时把 **Main file path** 指向该分支/目录下的 `app.py`。
> 但两个模型主题不同，独立仓库更便于在论文中分别给出链接。

## 推理链路（与训练脚本严格一致）

1. 按训练顺序取 10 个特征；缺失值用训练集均值（`scaler.mean_`）填补；
2. 标准化：`(x - mean_) / scale_`，scaler 在完整内部队列 581 例上拟合；
3. 构造 `xgb.DMatrix(x_scaled, feature_names=FEATURES)`；
4. `booster.predict()` 对 `survival:cox` 输出 `exp(margin)`，即**风险比（hazard ratio）**，
   数值越大风险越高，不是某一时点的绝对事件发生概率；
5. 个体解释使用 XGBoost 原生 `pred_contribs=True`（margin 尺度的树路径 SHAP 分解
   + bias 项），与训练脚本 `shap.TreeExplainer.shap_values()` 采用同一类算法，
   因此不需要安装 `shap`，显著降低云端依赖冲突风险；界面中给出
   `bias + ΣSHAP = log(HR)` 的运行时一致性校验。
   由训练脚本 SHAP 输出反推的基准偏置为 -0.1345921（标准差 2.5e-07，406 例恒定），
   `exp(-0.1345921) = 0.87407`；
6. 风险分层使用训练折 406 例风险评分的 33.3% / 66.7% 分位数
   （0.4116 / 1.2279），属于**描述性分层**，不是临床验证过的界值。

## 上线前建议确认的三点

1. **疾病与模型名称**：当前页面标题为通用的 "XGBoost-Cox Survival Risk Prediction Model"，
   建议按论文正式名称修改 `app.py` 中的 `st.title` / `page_title` 与 README 抬头。
2. **PNI 的编码含义**：由 `scaler_params.npz` 反推（均值 0.1446、标准差 0.3517 与
   `sqrt(p(1-p))` 完全吻合），该变量在训练数据中为 **0/1 二值指示变量**，
   界面已做成下拉选择；请按论文中的定义补充 `0` 与 `1` 的具体含义。
3. **影像组学特征单位/量纲**：7 个影像组学特征的输入范围按 `mean ± k·scale` 设定为
   宽松的软边界，默认值取队列均值；如需在论文中说明，请补充各特征的提取软件与定义。
   注意：由于 GBDT 非线性，"队列均值特征剖面"并不等于队列风险中位数（该默认剖面
   对应的风险比约为 3.61），界面中已就此给出提示。

## 模型性能（供 About 页与论文引用）

| 队列 | n | 事件数 | C-index | 95% CI |
|---|---|---|---|---|
| 训练 | 406 | 108 | 0.9456 | 0.9236–0.9677 |
| 内部测试 | 175 | 36 | 0.8113 | 0.7533–0.8692 |
| 外部验证 | 171 | 41 | 0.7552 | 0.6907–0.8196 |

## 部署超过 10 分钟仍无页面：排查与修复

**首要原因（概率最高）**：Community Cloud 默认 Python 3.12，而 `xgboost==2.0.3`
只提供到 cp311 的官方 wheel。若部署时未在 Advanced settings 手动选 3.11，
pip 会**从源码编译 XGBoost C++**，耗时 10–30 分钟甚至直接失败，页面自然一直不出现。

判断方法：在应用页右侧打开 **Logs**（需仓库写权限），若停留在
`Installing requirements...` 或出现 `Building wheel for xgboost` /
`ERROR: Could not build wheels for xgboost`，即可确认。

修复步骤（最快）：
1. `share.streamlit.io` → 打开该 app → 右上角菜单 → **Settings** → **Advanced settings**。
2. **Python version** 选 **3.11** → **Save** → **Reboot app**。
3. 观察 Logs：正常时应依次出现安装依赖、`Starting up`、应用 URL，全程约 2–5 分钟
   （本版新增 `shap==0.46.0`，会连带安装 numba / llvmlite / scikit-learn，比首版多 1–2 分钟）。

其他可能原因：
- 免费版应用长时间无访问会休眠，首次打开需等待数十秒唤醒（正常）。
- 依赖文件变更后 Community Cloud 会重新安装依赖，需数分钟。
- 若确实无法切换 Python 版本，可把 `requirements.txt` 中 `xgboost==2.0.3` 改为
  `xgboost==2.1.4`（提供 cp312 wheel），但**上线前必须在本地用同一病例核对预测值一致**，
  因为模型 JSON 由 2.0.3 保存。

## 页面与输出（本版）

- 界面改为渐变 hero 区、指标卡片、彩色风险分层条与分区标题；侧边栏给出模型摘要与性能。
- 默认载入 `case_show.csv` 中 **id = 136** 的阳性样本（DFS = 1，14.03 个月）：
  HR = 4.0223，训练折第 86.7 百分位，属高风险组。另有
  "Load example: case 136" 与 "Reset to cohort means" 两个快捷按钮。
- 预测后输出 **SHAP force plot**（`shap.TreeExplainer` + `shap.force_plot(..., matplotlib=True)`），
  红色特征推高 log-hazard、蓝色特征降低；图下给出 base value、SHAP 之和与
  log-hazard margin 的一致性说明。批量预测与模型信息页保留。

## 免责声明

仅供研究使用，非医疗器械，不得作为临床决策的唯一依据。
