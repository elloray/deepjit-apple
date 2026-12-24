# Core AI 图后端的五组消融

本分支从 `f8cd3b9` 分出。通用的布局、分块、缓存、设备选择与请求复用位于 `deep_jit/coreai`。样例层的权重、头数、序列长度、缓存控制与验证在 `examples/coreai`。新候选需要显式启用。没有替换模型、重训或引入量化。

## 复现

在 Apple silicon 和支持 Core AI 的 macOS 上准备 [README](README.md) 中的工具链。使用一个有足够空间的新目录，已有 Python 环境可设置 `DEEPJIT_COREAI_VENV`。将 macmon 放在 PATH 中可收集能耗。以下命令使用同一个 `/tmp/ane-optimization-benchmark.lock`，一次只运行一组。保留原始输出，比较不同实现时使用单独的输出目录。

```sh
export D=/absolute/path/to/isolated/build-area
export DEEPJIT_COREAI_VENV=/absolute/path/to/prepared/venv
export VECLIB_MAXIMUM_THREADS=1
examples/coreai/run.sh --check-only
examples/coreai/run.sh --ablate --encoder 513 --decoder 33
```

如需逐项复核，在 [README](README.md) 的独立构建环境中进入仓库根目录，设置对应的 `PYTHONPATH`、`USE_OS_COREAI`、`COREAI_JIT_CACHE_DIR`、临时目录、HOME 及缓存目录。下面的 `R` 应是新目录。直接执行内部 worker 会跳过排他锁。

```sh
R="$D/results"
python -m examples.coreai.probes "$R/probes.json"
python -m examples.coreai.boundaries --out "$R"
python -m examples.coreai.boundaries --out "$R" --backings
python -m examples.coreai.audit "$R"
python -m examples.coreai.benchmark all --ablate --encoder 513 --decoder 33 --out "$R/ablation"
python -m examples.coreai.report "$R/ablation"
python -m examples.coreai.route encoder 513 --ablate --out "$R/ablation"
python -m examples.coreai.route decoder 33 --steps 16 --ablate --out "$R/ablation"
```

## 验证设计

1. **布局和绑定**。按元素记录形状和步长，FP16 末轴对齐 64 字节仅用于估算。用负步长 -2 的切片逐元素验证长度 1、7、31、32、33、63、64、65、127、128、129。在 2×14×21×33 的 NHWC 输入上核对 7×7 分窗的索引顺序和逆变换。窗口必须能精确覆盖输入。对 1×32×1×65 的加法分别比较连续、重新打包、已有 SDK 数组、描述符、不同后备存储和约束。按实际绑定方法解释结果。可写视图需要验证别名和回读。
2. **查询分块**。保持完整 K/V，沿全局查询坐标切同一份加性遮罩。批量头和逐头两种实现分别测 128、256、512。513 的每一种分法都留下 1 个查询。对 B=2、H=3、D=16，验证 97 个交叉注意力键以及 524 个带 11 位偏移的因果键。每个查询至少有一个可见键。超过 128 组分块和头的组合会被拒绝，防止静态图膨胀。无需推断编译器是否物化每个分块。
3. **形状和缓存**。比较单静态入口、动态入口、同一资产的两个静态入口 513 和 514，另用加法图检查 11 个入口。多入口失败隔离只覆盖成功打开模型之后可捕获的函数加载错误。分层记录构图及冻结、资产构建或复核、模型打开和首次调用。另比较每次对可变权重重新快照和复用冻结权重，两者均重复命中同一 DeepJIT 内存 Kernel 并执行前向。没有 Apple 专门化缓存命中的直接计数。
4. **设备及选择**。对照 GPU、ANE、系统默认和仅 CPU。Profiler 和资产摘要独立于正式计时。保留基线与原候选顺序，对不足 3% 的变化采取稳定选择。校准排名与独立评估分开，后者仅排除失败者。回退仅在分配状态和启动计算之前发生，并遵守调用者指定的设备偏好。系统调度仍由 Core AI 决定。
5. **KV 和请求复用**。以 33 个位置预填，容量向上对齐到 64，随后连续解码 16 次。比较完整重算、原显式和原生方案、固定容量先写后读、分离 K/V 的通道布局和逐头布局。固定方案用独热槽覆盖并仅开放到当前索引，当前 token 恰好一次。槽更新要求有限数值。原生状态变更仍依赖示例内已有的 1.0.0 私有兼容层。两路交错请求核对预填、每一步输出及缓存有效前缀、未写尾部、重置和换提示词。单独验证请求内可复用的多头交叉注意力投影。轻量复用计时对照是在三个查询间复用相同纯函数的 SDK 输出。

## 读数边界

- 校准种子为 71，独立评估为 907，路由回放为 1234。FP16 用独立 NumPy FP32 对照，相对 L2 必须小于 0.005。输入和权重来自相同的量化前向输入精度。精确重排、绑定和整数范围内的复用结果逐元素比较。失败候选保留日志并排除。
- 每个可比较的计时点经过至少 12 次和 450 ms 预热，随后至少 2 秒，三轮轮换顺序。报告三轮均值的中位数。单次解码和预填分项用于校准，独立评估直接计时新建会话、预填和 16 次解码的整次请求，每步交付主机输出。编码器止于 SDK 输出就绪。时间覆盖一个示例层。
- 能量按 macmon 的芯片平均功率与同一窗口的调用耗时相乘，至少 10 个有效采样点，未扣空闲功耗。后台负载、热状态和系统缓存会影响结果。RSS 是独立子进程的峰值，可能包含 FP32 参考计算。它不提供 ANE 独立分配量。功耗通道和设备偏好均不能证明整图执行位置。
