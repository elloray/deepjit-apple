# M4 上的 ANE 函数重开与长序列实验

本次在独立分支 `codex/coreai-ane-optimizations` 接续 `8d79a41`。设备为 Apple M4 16 GiB，macOS 27.0.1，系统 Core AI，Python coreai-core 1.0.0。实验、诊断和推理回放均遵守 `/tmp/ane-optimization-benchmark.lock`。内盘可用空间一度低于 2 GiB，当时在发出请求前退出，恢复容量后才重新排队。所有独立资产、测量输出和临时目录都在 DevProjects。

## 把失败定位到函数加载

[加载对照逐次记录](measurements/m4-long-20261224/loads.csv) 包含 18 个独立进程的重开探针和 28 个进程的配对实验。每次先校验 DeepJIT 清单、工具链和内容摘要，然后分别调用 SDK 的模型加载和两个函数加载。无推理、无状态分配。每个错误只读取探针自身 PID 对应的日志。

- 在先前失败的 33 长度 full 资产上，18 次模型加载均成功。ANE 偏好有 5/6 次成功打开两个函数，GPU 为 6/6，系统默认是 0/6。交换 prefill 与 decode 的顺序未找到只针对某个入口的失败。默认偏好在两个目录下都报程序加载内存不足，跟 ANE 偏好的错误信号不同。
- ANE 偏好出现 `Foundation._GenericObjCError 0` 时，MPSGraph 初始化日志指出无法按 `cacheIdentifier` 加载。随后对四个不同的 KV 资产做对照，分别是 fixed、explicit、split_channels 和 split_heads。每行都是独立的进程，按表中顺序对每个目标执行。对照资产为 full。

| 动作 | 两入口均成功 | 模型打开时间中位数，ms |
|---|---:|---:|
| 在旧目录首次打开目标 | 0/4 | 7.16 |
| 相同条件重试 | 0/4 | 5.20 |
| 在空目录打开另一模型 | 4/4 | 285.08 |
| 回到旧目录打开目标 | 0/4 | 4.96 |
| 在空目录打开同一目标 | 4/4 | 371.70 |
| 旧目录重新打开目标 | 4/4 | 4.88 |
| 旧目录再次确认 | 4/4 | 4.99 |

失败的 12 个进程均有上述缓存标识日志，两个函数都失败。证据支持“相同模型的底层可执行资源无法按旧标识重开”这一解释。没有证据区分系统驱逐、资源压力、缓存失效策略或 SDK 缺陷。成功重开也不证明专门化缓存命中。上表仅含模型打开环节，不含新进程启动、函数加载及重试总成本。

[Apple 的专门化和缓存说明](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching) 描述了设备、模型与专门化选项的关系。[Swift 的模型缓存查询](https://developer.apple.com/documentation/coreai/aimodelcache/model%28for%3Aoptions%3A%29) 允许区分缓存不存在和已有资产加载失败。本机 Python 1.0.0 的公开运行时接口未提供同等查询，本实验没有清理任何原有缓存或全局资源。

## 恢复策略

`Runtime(device="ane", recovery_dir=private_directory)` 显式开启，调用者提供存在且可写的私有目录。默认关闭。仅拦截 ANE 偏好下 `load_function` 返回的特定 Foundation 错误，每个顶层 compile 或 load 最多一次。父进程在资产锁内启动受 60 秒超时限制的子进程，用临时 HOME 及 CFFIXED_USER_HOME 校验和打开同一模型、同一设备偏好。子进程不再次申请资产锁，也不做推理。子进程结束后父进程重新打开模型。回收的只有本次创建的临时目录，原有资产和目录不变。

`jit.load_recovery(kernel)` 返回该内核首次加载时的恢复记录。未发生恢复时返回 None。受限设备、其他错误、资产损坏及失败的推理都不触发该步骤。多入口静态族的单入口隔离策略保留。进程需能用当前 Python 导入相同后端，且能负担一次额外加载。诊断选项不会使 SDK 对物理执行设备作出保证。
