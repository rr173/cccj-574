# 点云审签工作区（`laspy.review_workspace`）

本目录在既有的内存映射读写之外，新增了一个**本地、单进程、多调用方**的审签工作区。
它解决的问题是：`laspy` 的可写内存映射（`laspy.mmap`）会直接改写原 LAS，两班人员
各自手里的点表无法并存、也无法把一组更正作为一笔可审签的提交。工作区把源 LAS 当作
**固定的只读事实**，把所有审签改动记录在源文件旁边的工作区目录里。

覆盖范围：

- 源文件为**未压缩** LAS 1.4、标准 **6 号点格式**（30 字节记录、无额外维度）；
  其他版本 / 格式 / LAZ 在打开阶段以 `InvalidSource` 拒绝；
- 点以源文件中**从 0 开始**的序号访问；
- 每笔更正只写两个字段：`classification` 与 `withheld`；
- 源 LAS 与其他点字段（坐标、强度、回波、GPS 时间……）保持原样。

## 快速使用

```python
import laspy

# 1) 建立工作区（源 LAS 不变；工作区文件可放在同一目录或单独目录）
ws = laspy.create_review_workspace("flightline.las", "review/")

# 2) 一班人开一笔更正
correction = ws.begin_correction()          # 固定在打开时的已确认版本
pts = correction.read([0, 17, 4096])        # 读点（含本笔已暂存的改动）
correction.set_classification([0, 17], 2)   # 地面点
correction.set_withheld([4096], True)       # 屏蔽点
info = correction.commit()                  # 整笔确认，或整笔抛出 ConflictError

# 3) 另一班人拿着旧点表继续核对：读事务固定在打开时的版本
txn = ws.begin_read()
txn.read([0, 17, 4096])

# 4) 审签员登记具名快照，之后按名称重开
ws.create_snapshot("2026-12-12 morning")
snapshot = ws.open_snapshot("2026-12-12 morning")
snapshot.read([0, 17, 4096])

# 5) 收工前整理，读事务 / 快照不受影响
ws.compact()
ws.close()

# 进程重启后
ws = laspy.open_review_workspace("flightline.las", "review/")
```

## 语义保证

### 一笔更正

- `Correction.read()` 基于**打开时的已确认版本**，并叠加本笔尚未确认的写入；
  别人之后确认的更正对本笔不可见（提交时按冲突检测处理）。
- `commit()` 是**全有或全无**的：
  - 若本笔要写的某个字段，在它打开之后被**其他已确认提交实际写过**（写-写冲突），
    即使那次提交把值改回了原值，整笔拒绝，`ConflictError.conflicts` 给出全部冲突的
    `(点序号, 字段)`，`point_index` / `field` 可分别访问；
  - 两笔只改**同一点的不同字段**时都能成功，两项修改都生效；
  - 提交成功后整笔对新打开读者可见，且是原子的一笔。
- 冲突判定基于**是否写过**，不是“值是否不同”。

### 快照

- `create_snapshot(name)` 把当前最新完整已确认版本登记为只读快照；可同时保留任意
  多个（含至少两个），进程重启后按名称分别读到**登记时**的点值；
- 快照有自己的小文件，不依赖之后会被整理删除的日志段。

### 整理（compaction）

- `compact()` 把累积的更正重写为一份紧凑基线；
- 整理进行中：已有读事务 / 快照继续读；另一笔更正仍可确认；整理结果**包含整理期间
  已确认的更正**（整理收尾时会把慢阶段期间新增的记录追加进新日志段）。

### 崩溃恢复

- 提交是一笔带 CRC 的定长记录，追加后 `fsync` 才返回；尾部被截断或损坏的记录在下次
  打开时被忽略并截掉，之前的已确认提交全部保留；
- 整理先写并 `fsync` 新基线与新日志，最后原子替换清单；中断时旧清单仍指向完整数据；
- 快照文件先 `fsync` 再登记；只写了一半、未登记的临时文件 / 快照在下次打开时清理；
- 进程被强制终止时，**最后一笔未确认的更正**可能整笔保留或整笔丢弃（都符合要求）；
  恢复后仍可确认新更正与再次整理。

### 多调用方与外部写入

- 工作区由一个进程管理；同进程内 `open_review_workspace` 对同一目录返回**同一个**
  句柄（`get_review_workspace` 显式复用），因此各调用方共享同一份已确认版本与同一
  日志句柄；
- 工作区对日志文件持有 POSIX `flock` 独占租约，第二个进程打开同一工作区会得到
  `WorkspaceInUse`（进程退出自动释放，不会因强杀而残留）；
- 源文件假定没有外部写入；若大小 / 点数变化，重开时以 `SourceChanged` 报告。

## 磁盘占用

`ReviewWorkspace` 的工作区文件只有三类：清单、基线（点序号 + 两个值 + 写序号）、
日志段，加上每个快照一个文件。快照与基线每个被改点约占 10 字节，日志每笔更正每点
约 17 字节。`workspace_storage(directory)` / `workspace_disk_usage(directory)` 汇总
这些文件的逻辑长度（**不含源 LAS**），包括尚未清理的临时文件。

验收场景（`scripts/review_workspace_acceptance.py`）：200 万点源，散布 8,192 点连续
96 批更正（每批同时改分类与屏蔽位），第 16、48 批后各登记快照，全部确认后整理。
实测工作区总占用 **443,452 B（0.423 MiB）**，远低于 4 MiB 上限。

```bash
python scripts/review_workspace_acceptance.py --workdir /tmp/rvw-accept
```

## 主要入口

| 入口 | 说明 |
| --- | --- |
| `create_review_workspace(source, directory=None)` | 新建工作区（源 LAS 只读） |
| `open_review_workspace(source, directory=None)` | 重开工作区，恢复全部已确认提交与快照 |
| `ReviewWorkspace.begin_correction()` | 开一笔写入事务 |
| `ReviewWorkspace.begin_read()` | 开一个固定版本的读事务 |
| `ReviewWorkspace.create_snapshot(name)` | 登记具名只读快照（`open=True` 直接返回视图） |
| `ReviewWorkspace.open_snapshot(name)` | 按名称重开快照 |
| `ReviewWorkspace.compact()` | 整理累积的更正数据 |
| `workspace_storage(directory)` / `workspace_disk_usage(directory)` | 统计工作区文件占用 |

异常：`InvalidSource`、`SourceChanged`、`WorkspaceExists`、`WorkspaceNotFound`、
`WorkspaceCorrupted`、`WorkspaceClosed`、`WorkspaceInUse`、`SnapshotExists`、
`ConflictError`（均继承自 `ReviewWorkspaceError` / `LaspyException`）。
