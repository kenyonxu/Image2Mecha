# Image2Mecha 流程笔记（知惠）

> 日期：2026-12-30  
> 仓库：[koiusa/Image2Mecha](https://github.com/koiusa/Image2Mecha)（上游，MIT）  
> 本地 fork：`~/github/Image2Mecha`，`origin = kenyonxu/Image2Mecha`，`upstream = koiusa/Image2Mecha`  
> 状态：**只读参考，目前不接入任何项目**

## 一句话

它不是“AI 端到端图生 3D”，而是一条**机甲专用的软表面（硬表面）建模流水线**：
AI 写 Blender 建模代码、生成四面视图，OpenCV 与原图对齐测量，Blender/Unreal 负责组装、动画、渲染和检查。

## 内部流程

| 阶段 | 做什么 | 谁来做 |
|---|---|---|
| `new` | 从原画建一个带模板的工程目录 | 确定性脚本 |
| `views` | 按部位生成正/侧/背/顶四面图，补齐不可见角度 | Codex 或 OpenAI 图像 API；也可以**自己提供四面图** |
| `trace` | 从四面图提取轮廓、分割线、螺栓等型纸，切机体 | OpenCV，确定性 |
| `look` / `fit` / `part` | 在原画上标定、解相机/尺寸/关节角，量偏差 | 确定性数学/OpenCV |
| `match` / `light` / `lock` | 同机位重绘对照、从原画解光强、锁住已解出的尺寸 | Blender + 确定性脚本 |
| `check` / `bones` | 检查落地、重心、对称、翻转、穿插；生成骨骼表 | 确定性脚本 |
| `turn` / `anim` / `blend` / `ue` | 多方向预览、动作检查、Blender/Unreal 输出 | Blender/Unreal + 确定性脚本 |
| `all` | 只重跑依赖已变化的阶段 | `tools/deps.py` |

## AI 用在哪里

### 1. 写建模代码

- 由 Claude Code 按 `.claude/skills/image-to-mecha/SKILL.md` 的流程，写每个部位的 `parts/*.py` 和骨架 `rig.py`。
- `flow.py` 与 83 个 Python 工具本身没有绑定 Anthropic API；它依赖的是“能按规范写几何代码并多轮修改”的 Coding Agent。
- **可替换**：国产 Coding 模型/其他 Agent 也能做；工艺检查由 `flow.py check` 和测试负责。模型强弱主要影响需要迭代几轮。

### 2. 生成四面图

- `tools/views.py` 里有最明确的供应商绑定：
  - 默认调用 Codex 可执行文件；或
  - `--api` 走 OpenAI `/images/edits`，默认模型写死为 `gpt-image-2.6-sunburst`。
- **可绕过**：README 明确说，自己把四面图放进 `refs/<部位>/views.png` 即可，不调用图像模型；有同姿态的多方向照片时可走照片测量路线。
- **可改造**：把本地图像服务封装成兼容 `/v1/images/edits` 的接口，或直接改 `views.py` 接本地生图工具。

### 3. 其余都是确定性程序

OpenCV 量图、numpy/scipy 几何、Blender 组装和 IK、动画生成、视频检查、回归比对——不需要模型。

## 本地替换时的关键判断

- **最脆的是四面图一致性，不是“画面好不好看”**：同一个部件在四个方向的形状、宽度和细节要能对上。本地生图若每张都好看但细节漂移，后续几何测量会整体跑偏。
- 四面图不达标时，优先用**手画/照片/粗 3D 代理**补齐，而不是继续换更强的代码模型。
- 反过来，四面图过关后，较弱的 Coding 模型通常也能通过多轮 `check`/`match` 迭代收敛；检查会告诉它哪里错。
- 模型替换实验要分变量：
  1. 先跑 `flow.py env` 与 `flow.py test`，确认 Blender/OpenCV/FFmpeg 环境；
  2. 手给四面图，跑完整几何流水线；
  3. 换 Coding 模型写 `parts`/`rig`；
  4. 最后才换本地图像生成四面图。

## 运行前提

- Windows 11（实测环境），带光线追踪的 GPU；
- Blender 5.3；Unreal Engine 5.8（可选，只影响 Unreal 渲染/预览）；
- Python 3.12/3.13，依赖见 `requirements.txt`（numpy/scipy/Pillow/opencv-python-headless）；
- Git LFS、FFmpeg 在 PATH；
- 四面图走 Codex/OpenAI 时需要对应登录或 `OPENAI_API_KEY`。

## 对咱们目前的价值

**暂时不用**：世缘录/修仙模拟器/像素线当前都不是机甲 3D 资产流水线；本项目需要独立的 3D 制作环境。

**可长期借的思路**：

1. AI 不只用来生图，而是写**可执行、可复现的参数化建模代码**；
2. 生成之后有**确定性测量与验收**：重心、落地、穿插、关节、动画、回归；
3. 用“只重跑依赖变化的阶段”的工程图来管理资产迭代；
4. 多角度补全后再做几何拟合，不让单个模型自由发挥。

## 备注

- 上游 MIT；用作公开/商用资产时，原画版权归原作者，README 也专门提醒了这一点。
- 本笔记是知惠按仓库 README、`flow.py`、`tools/views.py`、`tools/pc.py` 与技能文件整理；具体行为以仓库版本为准。
