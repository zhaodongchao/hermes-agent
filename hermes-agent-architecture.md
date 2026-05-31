# Hermes Agent 核心功能与技术架构学习文档

## 1. 项目概述

Hermes Agent 是一个支持多平台、多模型、工具调用的 AI Agent 框架。核心特性包括：
- **对话循环**：支持工具调用的自动对话循环
- **多平台网关**：Telegram、Discord、Slack、WhatsApp 等消息平台适配
- **工具系统**：自动发现、注册和调用的工具架构
- **插件扩展**：支持内存提供者、模型提供者、通用插件
- **技能系统**：内置技能和可选技能的管理
- **TUI 界面**：基于 Ink (React) 的终端用户界面

---

## 2. 核心架构

### 2.1 AIAgent 类（对话引擎）

**文件**: [run_agent.py](file:///home/zhaodc/projects/hermes-agent/run_agent.py)

`AIAgent` 是 Hermes 的核心对话引擎，管理对话流、工具执行和响应处理。

```python
class AIAgent:
    def __init__(
        self,
        base_url: str = None,
        api_key: str = None,
        provider: str = None,
        api_mode: str = None,
        model: str = "",
        max_iterations: int = 90,
        enabled_toolsets: List[str] = None,
        disabled_toolsets: List[str] = None,
        quiet_mode: bool = False,
        save_trajectories: bool = False,
        platform: str = None,
        session_id: str = None,
        skip_context_files: bool = False,
        skip_memory: bool = False,
        credential_pool=None,
        # ... 60+ 参数
    ):
        """Forwarder — see ``agent.agent_init.init_agent``."""
        from agent.agent_init import init_agent
        init_agent(self, ...)
```

**核心对话循环**:

```python
def run_conversation(self, user_message: str, system_message: str = None,
                     conversation_history: list = None, task_id: str = None) -> dict:
    while (api_call_count < self.max_iterations and self.iteration_budget.remaining > 0) \
            or self._budget_grace_call:
        if self._interrupt_requested: break
        response = client.chat.completions.create(model=model, messages=messages, tools=tool_schemas)
        if response.tool_calls:
            for tool_call in response.tool_calls:
                result = handle_function_call(tool_call.name, tool_call.args, task_id)
                messages.append(tool_result_message(result))
            api_call_count += 1
        else:
            return response.content
```

**关键设计**:
- `__init__` 是转发器，实际初始化在 [agent/agent_init.py](file:///home/zhaodc/projects/hermes-agent/agent/agent_init.py) 的 `init_agent()` 中
- 支持同步和异步工具调用
- 内置迭代预算和优雅调用机制
- 支持中断请求处理

---

### 2.2 工具系统（Tools）

#### 2.2.1 工具注册中心

**文件**: [tools/registry.py](file:///home/zhaodc/projects/hermes-agent/tools/registry.py)

工具采用自注册模式，每个工具文件在模块级别调用 `registry.register()` 声明其 schema、handler 和元数据。

```python
class ToolEntry:
    """Metadata for a single registered tool."""

    __slots__ = (
        "name", "toolset", "schema", "handler", "check_fn",
        "requires_env", "is_async", "description", "emoji",
        "max_result_size_chars", "dynamic_schema_overrides",
    )

    def __init__(self, name, toolset, schema, handler, check_fn,
                 requires_env, is_async, description, emoji,
                 max_result_size_chars=None, dynamic_schema_overrides=None):
        self.name = name
        self.toolset = toolset
        self.schema = schema
        self.handler = handler
        self.check_fn = check_fn
        self.requires_env = requires_env
        self.is_async = is_async
        self.description = description
        self.emoji = emoji
        self.max_result_size_chars = max_result_size_chars
        self.dynamic_schema_overrides = dynamic_schema_overrides
```

**工具发现机制**:

```python
def discover_builtin_tools(tools_dir: Optional[Path] = None) -> List[str]:
    """Import built-in self-registering tool modules and return their module names."""
    tools_path = Path(tools_dir) if tools_dir is not None else Path(__file__).resolve().parent
    module_names = [
        f"tools.{path.stem}"
        for path in sorted(tools_path.glob("*.py"))
        if path.name not in {"__init__.py", "registry.py", "mcp_tool.py"}
        and _module_registers_tools(path)
    ]

    imported: List[str] = []
    for mod_name in module_names:
        try:
            importlib.import_module(mod_name)
            imported.append(mod_name)
        except Exception as e:
            logger.warning("Could not import tool module %s: %s", mod_name, e)
    return imported
```

**依赖链**:
```
tools/registry.py  (no deps — imported by all tool files)
       ↑
tools/*.py  (each calls registry.register() at import time)
       ↑
model_tools.py  (imports tools/registry + triggers tool discovery)
       ↑
run_agent.py, cli.py, batch_runner.py, environments/
```

#### 2.2.2 工具集定义

**文件**: [toolsets.py](file:///home/zhaodc/projects/hermes-agent/toolsets.py)

```python
# Shared tool list for CLI and all messaging platform toolsets.
_HERMES_CORE_TOOLS = [
    # Web
    "web_search", "web_extract",
    # Terminal + process management
    "terminal", "process",
    # File manipulation
    "read_file", "write_file", "patch", "search_files",
    # Vision + image generation
    "vision_analyze", "image_generate",
    # Skills
    "skills_list", "skill_view", "skill_manage",
    # Browser automation
    "browser_navigate", "browser_snapshot", "browser_click",
    "browser_type", "browser_scroll", "browser_back",
    "browser_press", "browser_get_images",
    "browser_vision", "browser_console", "browser_cdp", "browser_dialog",
    # Text-to-speech
    "text_to_speech",
    # Planning & memory
    "todo", "memory",
    # Session history search
    "session_search",
    # Clarifying questions
    "clarify",
    # Code execution + delegation
    "execute_code", "delegate_task",
    # Cronjob management
    "cronjob",
    # Cross-platform messaging
    "send_message",
    # Home Assistant
    "ha_list_entities", "ha_get_state", "ha_list_services", "ha_call_service",
    # Kanban
    "kanban_show", "kanban_list", "kanban_complete", "kanban_block",
    "kanban_heartbeat", "kanban_comment", "kanban_create", "kanban_link",
    "kanban_unblock",
    # Computer use
    "computer_use",
]
```

#### 2.2.3 工具调用处理

**文件**: [model_tools.py](file:///home/zhaodc/projects/hermes-agent/model_tools.py)

```python
def get_tool_definitions(
    enabled_toolsets: Optional[List[str]] = None,
    disabled_toolsets: Optional[List[str]] = None,
    quiet_mode: bool = False,
    skip_tool_search_assembly: bool = False,
) -> List[Dict[str, Any]]:
    """Get tool definitions for model API calls with toolset-based filtering."""
    # Fast path: memoized result when the caller doesn't need stdout prints.
    if quiet_mode:
        try:
            from hermes_cli.config import get_config_path
            cfg_path = get_config_path()
            # ... cache logic
        except Exception:
            pass
    # ... schema filtering and check_fn probing
```

**异步桥接**:

```python
def _run_async(coro):
    """Run an async coroutine from a sync context."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        # Inside an async context (gateway, RL env) — run in a fresh thread
        import concurrent.futures
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = pool.submit(_run_in_worker, coro)
        try:
            return future.result(timeout=300)
        except concurrent.futures.TimeoutError:
            # Cancel the coroutine inside its own loop
            ...
    # ... persistent loop for CLI path
```

---

### 2.3 CLI 架构

**文件**: [cli.py](file:///home/zhaodc/projects/hermes-agent/cli.py)

Hermes CLI 是一个交互式终端界面，使用 **Rich** 进行横幅/面板渲染，**prompt_toolkit** 进行带自动补全的输入。

```python
class HermesCLI:
    """Interactive CLI for Hermes Agent."""

    def __init__(self):
        self.agent = None
        self.session_id = None
        self.enabled_toolsets = None
        self.disabled_toolsets = None
        # ...

    def process_command(self, cmd: str):
        """Process a slash command."""
        canonical = resolve_command(cmd)
        if canonical == "new":
            self._handle_new(cmd)
        elif canonical == "model":
            self._handle_model(cmd)
        # ...
```

**斜杠命令注册中心**:

**文件**: [hermes_cli/commands.py](file:///home/zhaodc/projects/hermes-agent/hermes_cli/commands.py)

```python
@dataclass(frozen=True)
class CommandDef:
    """Definition of a single slash command."""

    name: str                          # canonical name without slash
    description: str                   # human-readable description
    category: str                      # "Session", "Configuration", etc.
    aliases: tuple[str, ...] = ()      # alternative names
    args_hint: str = ""                # argument placeholder
    subcommands: tuple[str, ...] = ()  # tab-completable subcommands
    cli_only: bool = False             # only available in CLI
    gateway_only: bool = False         # only available in gateway/messaging
    gateway_config_gate: str | None = None  # config dotpath

COMMAND_REGISTRY: list[CommandDef] = [
    CommandDef("new", "Start a new session", "Session", aliases=("reset",)),
    CommandDef("model", "Switch model", "Configuration", aliases=("provider",)),
    CommandDef("tools", "Manage toolsets", "Tools & Skills"),
    # ...
]
```

---

### 2.4 网关架构（Gateway）

**文件**: [gateway/run.py](file:///home/zhaodc/projects/hermes-agent/gateway/run.py)

网关是消息平台集成的入口点，管理多平台适配器的生命周期。

```python
class GatewayRunner:
    """Main class managing the gateway lifecycle."""

    def __init__(self):
        self.adapters: Dict[str, BasePlatformAdapter] = {}
        self.agent_cache: OrderedDict[str, AIAgent] = OrderedDict()
        self._active_sessions: Dict[str, Any] = {}
        # ...

    async def start_gateway(self):
        """Start all configured platform adapters."""
        for platform_name, config in self.platform_configs.items():
            adapter = self._create_adapter(platform_name, config)
            await adapter.connect()
            self.adapters[platform_name] = adapter
```

**平台适配器示例（Telegram）**:

**文件**: [gateway/platforms/telegram.py](file:///home/zhaodc/projects/hermes-agent/gateway/platforms/telegram.py)

```python
class TelegramAdapter(BasePlatformAdapter):
    """Telegram platform adapter."""

    def __init__(self, config: PlatformConfig):
        super().__init__(config)
        self.application: Optional[Application] = None
        self.bot: Optional[Bot] = None

    async def connect(self):
        """Connect to Telegram Bot API."""
        self.application = Application.builder().token(self.config.token).build()
        self.application.add_handler(CommandHandler("start", self._handle_start))
        self.application.add_handler(MessageHandler(filters.TEXT, self._handle_message))
        await self.application.initialize()
        await self.application.start_polling()

    async def _handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle incoming message."""
        event = MessageEvent(
            text=update.message.text,
            user_id=str(update.effective_user.id),
            chat_id=str(update.effective_chat.id),
            # ...
        )
        await self.process_event(event)
```

---

### 2.5 TUI 架构

**文件**: [tui_gateway/server.py](file:///home/zhaodc/projects/hermes-agent/tui_gateway/server.py)

TUI 是一个完整的 CLI 替代方案，通过 `hermes --tui` 激活。

**进程模型**:
```
hermes --tui
  └─ Node (Ink)  ──stdio JSON-RPC──  Python (tui_gateway)
       │                                  └─ AIAgent + tools + sessions
       └─ renders transcript, composer, prompts, activity
```

**关键组件**:
- **TypeScript**: 拥有屏幕渲染权
- **Python**: 拥有会话、工具、模型调用和斜杠命令逻辑
- **传输**: 基于 stdio 的换行分隔 JSON-RPC

```python
# tui_gateway/server.py
_sessions: dict[str, dict] = {}
_methods: dict[str, callable] = {}
_pending: dict[str, tuple[str, threading.Event]] = {}

# Async RPC dispatch
_LONG_HANDLERS = frozenset({
    "browser.manage",
    "cli.exec",
    "shell.exec",
    "session.resume",
    "session.branch",
    "session.compress",
    "skills.manage",
})
```

---

## 3. 状态管理

### 3.1 SQLite 会话存储

**文件**: [hermes_state.py](file:///home/zhaodc/projects/hermes-agent/hermes_state.py)

```python
class SessionDB:
    """SQLite-backed session store with FTS5 full-text search."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")  # WAL mode for concurrency
        self._init_schema()

    def save_session(self, session_id: str, messages: List[Dict], metadata: Dict):
        """Save session messages and metadata."""
        # ...

    def search_sessions(self, query: str) -> List[Dict]:
        """Full-text search across all session messages."""
        # Uses FTS5 virtual table
```

**设计决策**:
- **WAL 模式**: 支持并发读取 + 单写入
- **FTS5 虚拟表**: 快速全文搜索
- **会话拆分**: 通过 parent_session_id 链实现压缩触发的会话拆分

### 3.2 Hermes Home 管理

**文件**: [hermes_constants.py](file:///home/zhaodc/projects/hermes-agent/hermes_constants.py)

```python
def get_hermes_home() -> Path:
    """Return the Hermes home directory (default: ~/.hermes)."""
    override = get_hermes_home_override()
    if override:
        return Path(override)

    val = os.environ.get("HERMES_HOME", "").strip()
    if val:
        return Path(val)

    return Path.home() / ".hermes"
```

**Profile 支持**:
- 多实例完全隔离
- 每个 profile 有自己的 `HERMES_HOME` 目录
- 使用 `get_hermes_home()` 获取路径，永不硬编码 `~/.hermes`

---

## 4. 插件系统

### 4.1 通用插件

**文件**: [hermes_cli/plugins.py](file:///home/zhaodc/projects/hermes-agent/hermes_cli/plugins.py)

```python
class PluginManager:
    """Discovers and manages plugins."""

    def discover_plugins(self):
        """Discover plugins from ~/.hermes/plugins/, ./.hermes/plugins/, and pip entry points."""
        # ...

    def register_tool(self, name, schema, handler, check_fn=None):
        """Register a new tool via plugin."""
        registry.register(name=name, toolset="plugin", schema=schema, handler=handler, check_fn=check_fn)
```

**插件能力**:
- 注册生命周期钩子: `pre_tool_call`, `post_tool_call`, `pre_llm_call`, `post_llm_call`
- 注册新工具
- 注册 CLI 子命令

### 4.2 内存提供者插件

**文件**: [agent/memory_manager.py](file:///home/zhaodc/projects/hermes-agent/agent/memory_manager.py)

```python
class MemoryManager:
    """Orchestrates memory providers for the agent."""

    def __init__(self):
        self._providers: List[MemoryProvider] = []

    def add_provider(self, provider: MemoryProvider):
        """Add a memory provider. Only ONE external provider allowed at a time."""
        if len(self._providers) >= 1:
            logger.warning("Only one memory provider allowed at a time")
            return
        self._providers.append(provider)

    def build_system_prompt(self) -> str:
        """Build memory-related system prompt."""
        # ...

    def prefetch_all(self, user_message: str) -> str:
        """Pre-fetch relevant memory context."""
        # ...

    def sync_all(self, user_msg: str, assistant_response: str):
        """Sync turn to memory providers."""
        # ...
```

**内置内存提供者**:
- honcho, mem0, supermemory, byterover, hindsight, holographic, openviking, retaindb

---

## 5. 技能系统

### 5.1 技能目录结构

```
skills/
├── apple/
├── creative/
├── dogfood/
├── domain/
├── email/
├── gaming/
├── github/
├── media/
├── mlops/
└── yuanbao/

optional-skills/  #  heavier/niche skills, NOT active by default
```

### 5.2 SKILL.md 格式

```markdown
---
description: GitHub workflow skills for managing repositories, pull requests, code reviews, issues, and CI/CD pipelines using the gh CLI and git via terminal.
---
```

**标准字段**:
- `name`, `description`, `version`, `author`, `license`
- `platforms`: OS 限制列表 `[macos]`, `[linux, macos]`
- `metadata.hermes.tags`, `metadata.hermes.category`
- `metadata.hermes.config`: config.yaml 设置

---

## 6. 子代理架构（Delegation）

**文件**: [tools/delegate_tool.py](file:///home/zhaodc/projects/hermes-agent/tools/delegate_tool.py)

```python
def delegate_task(goal: str, context: str = None, toolsets: List[str] = None,
                  role: str = "leaf", tasks: List[Dict] = None) -> str:
    """Spawn a subagent with isolated context + terminal session.

    Args:
        goal: Task description for the subagent
        context: Additional context to pass to the subagent
        toolsets: Restricted toolsets for the subagent
        role: "leaf" (default, focused worker) or "orchestrator" (can spawn workers)
        tasks: Batch mode — list of tasks for parallel execution
    """
```

**子代理隔离**:
- 全新的对话（无父历史）
- 独立的 task_id（独立的终端会话、文件操作缓存）
- 受限的工具集（默认屏蔽 `delegate_task`, `clarify`, `memory`, `send_message`, `execute_code`）
- 专注的系统提示

**并发控制**:
```python
_DEFAULT_MAX_CONCURRENT_CHILDREN = 3
MAX_DEPTH = 1  # 默认扁平：parent (0) -> child (1)
```

---

## 7. 终端工具

**文件**: [tools/terminal_tool.py](file:///home/zhaodc/projects/hermes-agent/tools/terminal_tool.py)

```python
def terminal_tool(command: str, background: bool = False,
                  environment: str = "local", timeout: int = None) -> str:
    """Execute a command in various environments.

    Supported environments:
    - "local": Execute directly on the host machine
    - "docker": Execute in Docker containers
    - "modal": Execute in Modal cloud sandboxes
    - "ssh": Execute via SSH
    - "daytona": Execute in Daytona environments
    - "singularity": Execute in Singularity containers
    """
```

**环境后端**:
- [tools/environments/local.py](file:///home/zhaodc/projects/hermes-agent/tools/environments/local.py)
- [tools/environments/docker.py](file:///home/zhaodc/projects/hermes-agent/tools/environments/docker.py)
- [tools/environments/modal.py](file:///home/zhaodc/projects/hermes-agent/tools/environments/modal.py)
- [tools/environments/ssh.py](file:///home/zhaodc/projects/hermes-agent/tools/environments/ssh.py)
- [tools/environments/daytona.py](file:///home/zhaodc/projects/hermes-agent/tools/environments/daytona.py)

---

## 8. 配置系统

**文件**: [hermes_cli/config.py](file:///home/zhaodc/projects/hermes-agent/hermes_cli/config.py)

配置加载器有三种路径：

| Loader | Used by | Location |
|--------|---------|----------|
| `load_cli_config()` | CLI mode | `cli.py` — merges CLI-specific defaults + user YAML |
| `load_config()` | `hermes tools`, `hermes setup`, most CLI subcommands | `hermes_cli/config.py` — merges `DEFAULT_CONFIG` + user YAML |
| Direct YAML load | Gateway runtime | `gateway/run.py` + `gateway/config.py` — reads user YAML raw |

**配置位置**:
- **User config**: `~/.hermes/config.yaml` (settings)
- **Secrets**: `~/.hermes/.env` (API keys only)
- **Logs**: `~/.hermes/logs/` — `agent.log`, `errors.log`, `gateway.log`

---

## 9. 关键设计模式

### 9.1 懒加载模式

```python
# run_agent.py
# `from openai import OpenAI` is deliberately NOT at module top
# We expose `OpenAI` as a thin proxy object that imports the SDK on first call
from agent.process_bootstrap import OpenAI  # lazy proxy
```

### 9.2 上下文变量隔离

```python
# hermes_constants.py
_HERMES_HOME_OVERRIDE: ContextVar[str | object] = ContextVar(
    "_HERMES_HOME_OVERRIDE", default=_UNSET
)

def set_hermes_home_override(path: str | Path | None) -> Token:
    """Set a context-local Hermes home override."""
    value: str | object = _UNSET if path is None else str(path)
    return _HERMES_HOME_OVERRIDE.set(value)
```

### 9.3 异步桥接模式

```python
# model_tools.py
_tool_loop = None          # persistent loop for the main (CLI) thread
_tool_loop_lock = threading.Lock()
_worker_thread_local = threading.local()  # per-worker-thread persistent loops

def _get_tool_loop():
    """Return a long-lived event loop for running async tool handlers."""
    global _tool_loop
    with _tool_loop_lock:
        if _tool_loop is None or _tool_loop.is_closed():
            _tool_loop = asyncio.new_event_loop()
        return _tool_loop
```

### 9.4 检查函数 TTL 缓存

```python
# tools/registry.py
_CHECK_FN_TTL_SECONDS = 30.0
_check_fn_cache: Dict[Callable, tuple[float, bool]] = {}
_check_fn_cache_lock = threading.Lock()

def _check_fn_cached(fn: Callable) -> bool:
    """Return bool(fn()), TTL-cached across calls."""
    now = time.monotonic()
    with _check_fn_cache_lock:
        cached = _check_fn_cache.get(fn)
        if cached is not None:
            ts, value = cached
            if now - ts < _CHECK_FN_TTL_SECONDS:
                return value
    try:
        value = bool(fn())
    except Exception:
        value = False
    with _check_fn_cache_lock:
        _check_fn_cache[fn] = (now, value)
    return value
```

---

## 10. 测试架构

**文件**: [scripts/run_tests.sh](file:///home/zhaodc/projects/hermes-agent/scripts/run_tests.sh)

```bash
# 完整测试套件，CI 等价环境
scripts/run_tests.sh

# 单个目录
scripts/run_tests.sh tests/gateway/

# 单个测试
scripts/run_tests.sh tests/agent/test_foo.py::test_x
```

**子进程隔离**:
- 每个测试在全新的 Python 子进程中运行
- 使用 `multiprocessing.get_context("spawn")`
- 防止模块级 dicts/sets 和 ContextVars 泄漏

---

## 11. 文件依赖总结

```
run_agent.py              # AIAgent 类 — 核心对话循环
├── agent/agent_init.py   # AIAgent.__init__ 实际实现
├── model_tools.py        # 工具编排、发现、调用处理
│   └── tools/registry.py # 工具注册中心
│       └── tools/*.py    # 各工具实现
├── toolsets.py           # 工具集定义
├── hermes_state.py       # SQLite 会话存储
├── hermes_constants.py   # 路径和配置常量
└── hermes_logging.py     # 日志设置

cli.py                    # HermesCLI 类 — 交互式 CLI
├── hermes_cli/commands.py    # 斜杠命令注册中心
├── hermes_cli/config.py      # 配置加载
├── hermes_cli/skin_engine.py # 皮肤/主题系统
└── agent/display.py          # KawaiiSpinner 显示

gateway/run.py            # 网关运行器
├── gateway/platforms/*.py    # 各平台适配器
├── gateway/session.py        # 会话管理
└── gateway/config.py         # 网关配置

tui_gateway/server.py     # TUI JSON-RPC 后端
├── tui_gateway/transport.py  # 传输层
└── tui_gateway/slash_worker.py # 斜杠命令工作器

ui-tui/src/               # Ink (React) 终端 UI
├── app.tsx               # 主应用组件
├── gatewayClient.ts      # 网关客户端
└── app/components/       # UI 组件
```

---

## 12. 关键配置项

### 12.1 代理配置

```yaml
# ~/.hermes/config.yaml
model:
  provider: "openrouter"
  model: "anthropic/claude-3.5-sonnet"

agent:
  max_iterations: 90
  tool_delay: 1.0

delegation:
  max_concurrent_children: 3
  max_spawn_depth: 2
  child_timeout_seconds: 300
  subagent_auto_approve: false

terminal:
  cwd: "/home/user/projects"

display:
  skin: "default"
  tool_progress_command: true
```

### 12.2 环境变量

```bash
# ~/.hermes/.env
OPENROUTER_API_KEY="sk-or-v1-..."
ANTHROPIC_API_KEY="sk-ant-..."
TELEGRAM_BOT_TOKEN="..."
```

---

*文档生成时间: 2026-05-31*
*基于 Hermes Agent 代码库分析*
