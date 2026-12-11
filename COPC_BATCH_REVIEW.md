# COPC 批量复核接口（`laspy.copc_batch`）

本目录在 `laspy` 的 COPC 读取能力之上，新增了面向“一批带唯一编号的三维闭合
长方体测区”的**批量复核接口**。它解决的问题是：旧的 `laspy.CopcReader.query`
一次只接受一个空间范围；当该范围同时碰到完整点块与无法解压的点块时，一次查询
要么整体失败、要么拿不到本来可读的点，也无法区分“确实没有回波”与“坏数据导致
无法确认”。

接口的核心保证：

- 一次调用处理整批测区；层级页与点块在整批内**只读一次、只解压一次**，重叠
  测区共享读取成本；
- 每个测区交付所有**可核实**的范围内点，输出为
  `laspy.ScaleAwarePointRecord`（LAS 1.4 标准 7 号点记录，36 字节，原样保留全部
  字段、坐标比例 `scales` 与偏移 `offsets`）；
- 归属判断使用**源文件坐标**，闭合长方体，**边界上的点算在内**；
- 重叠处同一条源点记录会出现在每个覆盖它的测区中，且每个测区内只出现一次；
- 坏点块 / 坏层级页被隔离：其余可核实点照常交付，并逐条报告无法确认的源体素、
  字节位置与原因；
- 每个测区给出 `complete` 结论：真正无点且无缺测的完整测区
  （`complete=True, point_count=0, missing=()`）与“空结果但存在缺测”
  （`complete=False, missing=[...]`）严格区分；
- 文件头 / COPC 元数据 / 根层级页无法读取或不合法时，抛出
  `CopcFileRejected` 明确拒绝整份输入，不产出部分结果；
- 规划只依赖测区集合，与提交顺序无关；模块无进程级可变状态，同一进程处理坏
  文件后仍可受理合法文件。

支持范围：本地 COPC 1.0 文件路径（`str`/`os.PathLike`）或可寻址（seekable）
的二进制文件对象；LAS 1.4、标准点格式 7（36 字节、无扩展维度）。其他版本 /
格式 / 额外字节在打开阶段被明确拒绝。

## 快速使用

```python
import laspy
from laspy import batch_review, ReviewArea

areas = [
    # (唯一编号, (xmin, ymin, zmin), (xmax, ymax, zmax))
    (1, (635619.85, 848899.70, 406.59), (637000.00, 850500.00, 1200.0)),
    (2, (636000.00, 849000.00, 400.00),  (639000.00, 853000.00, 3000.0)),
    # 也可以直接传 ReviewArea / 扁平 6 元组 / dict / {id: Bounds}
    ReviewArea(3, (0, 0, 0), (100, 100, 100)),
    (4, (10, 10, 10, 20, 20, 20)),  # 扁平 (x0,y0,z0,x1,y1,z1)
]

result = batch_review("valley.copc.laz", areas)

for review in result.results:          # 按提交顺序
    print(review.area_id, review.point_count, review.complete, len(review.missing))
    pts = review.points                # ScaleAwarePointRecord，字段与比例/偏移原样保留
    print(pts.X[:5], pts.intensity[:5], pts.red[:5])
    for gap in review.missing:
        print(gap.code, gap.voxel, gap.byte_offset, gap.byte_size, gap.reason)

r1 = result[1]                         # 也可按编号取
summary = result.summary()             # JSON 可序列化的报告（含 bytes_read / ratio）
```

也可以使用可复用句柄：

```python
with laspy.BatchCopcReviewer("valley.copc.laz") as reviewer:
    result = reviewer.review(areas)
```

传入文件对象时（例如计量包装器），接口不会关闭调用方的对象：

```python
class CountingFile:
    def __init__(self, path):
        self.fh = open(path, "rb"); self.bytes_read = 0
    def read(self, n=-1):
        data = self.fh.read(n); self.bytes_read += len(data); return data
    def seek(self, o, w=0): return self.fh.seek(o, w)
    def tell(self): return self.fh.tell()
    def seekable(self): return True

meter = CountingFile("valley.copc.laz")
result = batch_review(meter, areas)
assert result.bytes_read == meter.bytes_read
```

等价导入路径 / 别名：`laspy.copc_batch.batch_review`、
`laspy.copc.batch_review`、`laspy.batch_review`、
`batch_query` / `batch_query_copc` / `review_copc_batch`；
类别名 `BatchCopcReviewer` / `CopcBatchReader` / `BatchCopcQueryReader`。

## 返回结构

- `BatchReviewResult`
  - `results: tuple[AreaReview, ...]`：按提交顺序；
  - `by_id` / `result[area_id]` / `result.get(id)`：按唯一编号访问；
  - `header`：解析出的 `LasHeader`（`scales`/`offsets`/点格式）；
  - `bytes_read`：从源读取的字节总数（按实际 `read` 返回字节计量，重复读取计入）；
  - `denominator_bytes` / `ledger_bytes` / `ledger`：读取台账与“各计一次”的
    预算基数；
  - `summary()`：可 JSON 序列化的整批报告。
- `AreaReview`
  - `area_id`、`area`（`ReviewArea`）；
  - `points: ScaleAwarePointRecord`：范围内可核实点，原始 36 字节记录逐字节过滤；
  - `complete: bool`：该测区涉及的所有相交源体素 / 层级分支是否都可确认；
  - `missing: tuple[MissingSource, ...]`：缺测报告（已排序、去重）。
- `MissingSource`
  - `code`：稳定机器码（见下表）；
  - `reason`：人类可读原因（含实际 / 请求字节、异常等）；
  - `voxel = (level, x, y, z)`：无法确认的源体素或引用所代表的分支键；
  - `byte_offset` / `byte_size`：对应点块或层级页引用的字节位置与声明长度；
  - `details`：结构化补充（如 `cycle_chain`、`foreign_keys`、`actual`）。

### 缺测码

| code | 含义 | 对测区完整性的影响 |
| --- | --- | --- |
| `chunk_truncated` | 相交点块读取短读 / 文件在块内截断 | 该体素点不交付，报告缺测 |
| `chunk_out_of_bounds` | 点块偏移超出文件或范围非法 | 同上 |
| `chunk_decompress_failed` | 点块读全但无法完整解压（含多种编解码策略均失败） | 同上 |
| `chunk_invalid` | 条目声明的点数 / 范围非法 | 同上 |
| `hierarchy_page_cycle` | 非根层级页引用成环（自环或互环）；环上页面的条目均不可采信 | 该引用代表的分支整体缺测 |
| `hierarchy_page_truncated` | 层级页短读 / 长度不是 32 字节整倍数 / 声明范围被截断 | 该页条目均不可采信 |
| `hierarchy_page_out_of_bounds` | 层级页引用越界（起点已在 EOF 之外等） | 同上 |
| `hierarchy_page_branch_mismatch` | 被引用页面不含其引用键本身，或含属于其他分支的条目（“冒用其他分支”） | 同上 |
| `hierarchy_entry_invalid` | 页内条目 `point_count` 取值非法 | 该条目分支缺测 |

页面级故障的隔离规则与任务一致：

- 根层级页本身读不到 / 结构非法 / 为空 → `CopcFileRejected` 拒绝整份输入；
- 相交的**非根**层级页出现上述故障时，只让受影响测区报告该引用分支缺测，
  **该页所有条目都不采信**；父层页面中已有的有效点块条目、以及其他独立分支
  仍正常交付；
- 成环检测沿“当前解析链”的页位置进行；环上页面登记为 cycle-tainted，其直接
  点块不提交，但环外的兄弟分支不受影响；
- 故障是否影响某个测区，只由“故障所代表体素的闭合立方体与测区盒是否相交”
  决定，因此与测区提交顺序无关。

## 读取额度设计

规划阶段先从根页出发，按所有测区盒的**并集**做几何剪枝，只展开与并集相交
的分支引用；随后：

- 每个层级页字节范围按 `(offset, size)` 缓存，整批最多读一次；
- 每个点块字节范围按 `(offset, size)` 去重，整批只读 / 解压一次，解压结果按
  各测区盒分别过滤；
- 所有读取都经过单一计量包装器，`bytes_read` 等于底层 `read` 实际返回字节之和；
  文件头由 `LasHeader` 的预取逻辑一次读完 `offset_to_point_data` 字节。

验收脚本 `scripts/copc_batch_acceptance.py` 会构造满足任务指标的合法文件
（24 个部分重叠测区；压缩点块 ≥ 16 MiB；页与公共元数据 ≤ 256 KiB；≥ 1/4
压缩块字节来自 ≥2 个测区共用的块、≥ 1/4 来自与所有测区不相交的块），并用
计量文件对象核对：

```bash
# 依赖：numpy、lazrs、pytest（本容器已通过 wheel 解包到 /home/node/pydeps，
# 并在 ~/.local/lib/python3.11/site-packages/copc_task_deps.pth 中注册）
python scripts/copc_batch_acceptance.py --workdir /tmp/copc-accept
```

最近一次实测（2026-12-11，本容器）：

- 压缩点块合计 **22.03 MiB**；页 + 公共元数据 **3193 B**；
- 共用块字节占比 **0.380**，全不相交块占比 **0.381**；
- 24 个测区的批交付与生成端真值记录、独立逐区解码器**完全一致**；
- 计量读取 **14,296,752 B**，与“头/元数据 + 所需页 + 相交块各计一次”的分母
  **相等（ratio = 1.0000，上限 1.25）**；
- 朴素逐区重复读取为 39,160,272 B，批量接口节省约 **2.74×**；
- 测区乱序结果逐编号一致；坏头文件抛出 `CopcFileRejected` 后同进程合法文件
  仍正常受理。

## 测试

```bash
python -m pytest tests/test_copc_batch.py -q          # 30 个新测试
python -m pytest tests/test_copc.py -q               # 上游 COPC 测试（无回归）
python -m pytest tests -q                            # 全量：859 passed, 18 skipped
```

`tests/test_copc_batch.py` 覆盖：与仓库自带 `simple.copc.laz` /
`simple_with_page.copc.laz` 及 `laspy.CopcReader` 的逐区对拍、重叠去重、边界
包含、输入校验、根拒绝、点块截断 / 越界 / 解压失败隔离、自环 / 互环、分支冒用、
页截断 / 越界、乱序一致性、坏文件后同进程恢复、计量与 JSON 报告。

测试用 COPC 构造器位于 `scripts/copc_fixture_factory.py`，可独立用于构造
合法或带指定损坏的 COPC 1.0 / 点格式 7 文件。

## 范围说明

- 仅支持 LAS 1.4 + 标准点格式 7（记录长 36，无 ExtraBytes）；其他输入在打开
  阶段抛出 `CopcFileRejected`；
- 不写 COPC（`laspy` 本身也不支持写 COPC VLR）；输出是内存中的点记录，可自行
  用 `laspy.LasData` 包装并以普通 LAS/LAZ 写出（去掉 COPC VLR）；
- 远程 HTTP 源不在本接口目标内（`CopcReader` 仍可用于 HTTP 单区查询）。
