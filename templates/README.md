# 英雄图标模板（可选）

识别“是哪个英雄”不需要训练模型，用你自己的截图做模板匹配即可：

```
templates/
  enemy/
    zed.png
    ahri.png
  ally/
    leesin.png
```

要求：

- 直接从**小地图**上截下来的图标，正方形，边长 20~40px（越接近实际渲染尺寸越准）。
- 文件名就是输出的英雄名（`hero` 字段）。
- 同一队伍一个英雄一张即可；多张不同皮肤/血条状态可以都放进去（文件名加后缀区分）。

用法：

```bash
python main.py run --source data/bench.mp4 --templates templates
```

没有模板时 `hero` 字段为空，其余功能不受影响；命中阈值默认 0.60，
可在 `HeroMatcher(root, thresh=...)` 或后续配置里调整。
