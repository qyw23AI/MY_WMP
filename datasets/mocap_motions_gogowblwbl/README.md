# gogowblwbl WMP AMP 参考

沿用 WBL 的 A1 足端重定向流程，从 `datasets/mocap_motions` 重做 `trot1`、`trot2`、`hop1` 和 `hop2`。每条 551 帧，50 Hz，61 列。关节和足端顺序均为 RR、RL、FR、FL，WMP 判别器读取 30 维 AMP 观测。

生成时使用的本地训练 MJCF 是 `resources/robots/gogowblwbl/xml/gogowblwbl.xml`，SHA-256 为 `9f093f3dfbb68ba52efe5bde6c6486854dafca5d7f30a2ce14d3ba70dadab272`。动作来源、足端拟合误差、关节余量、落地及自碰检查见 [retarget_report.json](retarget_report.json)。

```bash
mkdir -p /tmp/gogowblwbl-wmp-review
python isaaclab_migration/scripts/retarget_wblwbl_hops.py \
  --wbl-mjcf resources/robots/gogowblwbl/xml/gogowblwbl.xml \
  --output-dir datasets/mocap_motions_gogowblwbl \
  --review-dir /tmp/gogowblwbl-wmp-review --skip-render
```
