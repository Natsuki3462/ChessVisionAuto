# 探针（开发期自测）

这些脚本是**独立探针**，不参与正式程序，也不会被 `app/` 引用。它们的作用是复现问题、验证修复，跑法都是：

```bat
.venv\Scripts\python.exe tests\某个探针.py
```

## 干净环境直接可跑

| 脚本 | 验证内容 |
| --- | --- |
| `release_probe.py` | 发布前自检：无个人路径、`.gitignore` 覆盖、安装器清单、默认配置 |
| `turn_probe.py` | 执黑后手时的开局轮次推断 |
| `opponent_probe.py` | 等待对手落子时的容错着法匹配 |
| `engine_guard_probe.py` | 不可能局面不再让 Stockfish 崩溃（需要 `engine/stockfish.exe`） |

## 需要先标定一套样式

其余探针（`regress_probe`、`locate_probe`、`cnn_probe`、`autocheck_probe`、`ui_probe`、`style_probe` 等）会读取 `profiles/` 下的样式或调用真实屏幕，**请先在软件里完成一次「用当前画面标定」**，再运行。

它们原本是在某个具体样式上调参用的，换成别的皮肤后阈值可能需要微调——这是正常的，探针本身就是用来发现「哪里变了」。
