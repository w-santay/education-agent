"""
知识图谱 -- 管理知识点之间的依赖关系。

知识图谱是一个 DAG（有向无环图），用于：
1. 确定学习顺序（拓扑排序）
2. 检查前置知识是否达标
3. 推荐下一个可学习的知识点

面试要点：
- DAG拓扑排序算法（Kahn's / DFS）
- 前置知识检查的重要性
- 知识图谱 vs 知识树：图更灵活，一个节点可有多个前置
"""

import logging
from collections import deque

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class KnowledgeNode(BaseModel):
    """知识点节点。"""

    id: str
    name: str
    subject: str = "math"  # 学科
    difficulty: float = 0.5  # 难度 0-1
    description: str = ""
    prerequisites: list[str] = Field(default_factory=list)  # 前置知识点ID列表
    tags: list[str] = Field(default_factory=list)


class KnowledgeGraph:
    """
    知识图谱（DAG），管理知识点依赖关系。

    示例（初中数学）：
        加法 → 乘法 → 一元一次方程 → 二元一次方程组
                    → 因式分解 → 一元二次方程
    """

    def __init__(self) -> None:
        self.nodes: dict[str, KnowledgeNode] = {}
        self._adjacency: dict[str, list[str]] = {}  # node_id -> 后继节点列表
        self._reverse_adj: dict[str, list[str]] = {}  # node_id -> 前置节点列表

    def add_node(self, node: KnowledgeNode) -> None:
        """添加知识点。"""
        self.nodes[node.id] = node
        if node.id not in self._adjacency:
            self._adjacency[node.id] = []
        if node.id not in self._reverse_adj:
            self._reverse_adj[node.id] = []

        for prereq_id in node.prerequisites:
            if prereq_id not in self._adjacency:
                self._adjacency[prereq_id] = []
            self._adjacency[prereq_id].append(node.id)
            self._reverse_adj[node.id].append(prereq_id)

    def get_prerequisites(self, node_id: str) -> list[str]:
        """获取直接前置知识点。"""
        return self._reverse_adj.get(node_id, [])

    def get_successors(self, node_id: str) -> list[str]:
        """获取直接后继知识点。"""
        return self._adjacency.get(node_id, [])

    def get_all_prerequisites(self, node_id: str) -> set[str]:
        """获取所有前置知识点（递归）。"""
        visited: set[str] = set()
        queue = deque(self.get_prerequisites(node_id))
        while queue:
            pid = queue.popleft()
            if pid not in visited:
                visited.add(pid)
                queue.extend(self.get_prerequisites(pid))
        return visited

    def topological_sort(self) -> list[str]:
        """
        拓扑排序 -- Kahn算法。

        返回知识点的学习顺序：确保前置知识排在前面。
        面试常考：BFS版拓扑排序 vs DFS版，时间复杂度O(V+E)。
        """
        in_degree: dict[str, int] = {nid: 0 for nid in self.nodes}
        for nid in self.nodes:
            for succ in self._adjacency.get(nid, []):
                if succ in in_degree:
                    in_degree[succ] += 1

        queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
        result: list[str] = []

        while queue:
            nid = queue.popleft()
            result.append(nid)
            for succ in self._adjacency.get(nid, []):
                if succ in in_degree:
                    in_degree[succ] -= 1
                    if in_degree[succ] == 0:
                        queue.append(succ)

        if len(result) != len(self.nodes):
            logger.warning("Knowledge graph contains a cycle! Partial sort returned.")

        return result

    def get_ready_nodes(self, mastered_ids: set[str]) -> list[str]:
        """
        获取当前可以学习的知识点：前置知识全部掌握，但自己还未掌握。

        这是 Curriculum Agent 推荐下一个知识点的核心逻辑。
        """
        ready = []
        for nid, node in self.nodes.items():
            if nid in mastered_ids:
                continue
            prereqs = set(node.prerequisites)
            if prereqs.issubset(mastered_ids):
                ready.append(nid)
        return sorted(ready, key=lambda nid: self.nodes[nid].difficulty)

    def get_learning_path(self, target_id: str, mastered_ids: set[str]) -> list[str]:
        """
        生成到达目标知识点的最短学习路径。

        从target_id反向遍历，找出所有未掌握的前置知识，按拓扑序排列。
        """
        needed = self.get_all_prerequisites(target_id) - mastered_ids
        if target_id not in mastered_ids:
            needed.add(target_id)

        full_order = self.topological_sort()
        return [nid for nid in full_order if nid in needed]


def build_graph() -> KnowledgeGraph:
    """构建示例 Python 编程知识图谱（从入门到进阶）。"""
    graph = KnowledgeGraph()

    nodes = [
        # === 第一阶段：编程基础 ===
        KnowledgeNode(
            id="python_intro",
            name="Python 简介与环境搭建",
            difficulty=0.05,
            description="了解 Python 的特点、应用场景，安装 Python 和配置开发环境",
            tags=["基础", "环境"],
        ),
        KnowledgeNode(
            id="variables_types",
            name="变量与数据类型",
            difficulty=0.1,
            prerequisites=["python_intro"],
            description="学习整数、浮点数、字符串、布尔值等基本数据类型",
            tags=["基础", "变量"],
        ),
        KnowledgeNode(
            id="operators",
            name="运算符与表达式",
            difficulty=0.15,
            prerequisites=["variables_types"],
            description="算术运算符、比较运算符、逻辑运算符的使用",
            tags=["基础", "运算"],
        ),
        KnowledgeNode(
            id="input_output",
            name="输入与输出",
            difficulty=0.1,
            prerequisites=["variables_types"],
            description="使用 input() 和 print() 进行用户交互",
            tags=["基础", "IO"],
        ),

        # === 第二阶段：控制流程 ===
        KnowledgeNode(
            id="conditional_stmt",
            name="条件语句 (if/elif/else)",
            difficulty=0.2,
            prerequisites=["operators"],
            description="根据条件执行不同的代码分支",
            tags=["控制流", "条件"],
        ),
        KnowledgeNode(
            id="loops",
            name="循环结构 (for/while)",
            difficulty=0.25,
            prerequisites=["conditional_stmt"],
            description="使用 for 和 while 循环重复执行代码",
            tags=["控制流", "循环"],
        ),
        KnowledgeNode(
            id="loop_control",
            name="循环控制 (break/continue/pass)",
            difficulty=0.3,
            prerequisites=["loops"],
            description="掌握 break、continue、pass 的用法",
            tags=["控制流", "循环"],
        ),

        # === 第三阶段：数据结构 ===
        KnowledgeNode(
            id="lists",
            name="列表 (List)",
            difficulty=0.2,
            prerequisites=["variables_types"],
            description="列表的创建、索引、切片、常用方法",
            tags=["数据结构", "序列"],
        ),
        KnowledgeNode(
            id="tuples",
            name="元组 (Tuple)",
            difficulty=0.2,
            prerequisites=["lists"],
            description="元组的特性及其与列表的区别",
            tags=["数据结构", "序列"],
        ),
        KnowledgeNode(
            id="strings_advanced",
            name="字符串高级操作",
            difficulty=0.25,
            prerequisites=["variables_types"],
            description="字符串格式化、常用方法、正则表达式基础",
            tags=["数据结构", "字符串"],
        ),
        KnowledgeNode(
            id="dictionaries",
            name="字典 (Dictionary)",
            difficulty=0.3,
            prerequisites=["lists"],
            description="键值对存储、字典的增删改查、遍历",
            tags=["数据结构", "映射"],
        ),
        KnowledgeNode(
            id="sets",
            name="集合 (Set)",
            difficulty=0.25,
            prerequisites=["lists"],
            description="集合的去重特性、交集并集差集运算",
            tags=["数据结构", "集合"],
        ),
        KnowledgeNode(
            id="comprehensions",
            name="推导式 (列表/字典/集合)",
            difficulty=0.35,
            prerequisites=["lists", "dictionaries", "loops"],
            description="使用推导式简洁地创建数据结构",
            tags=["高级语法", "推导式"],
        ),

        # === 第四阶段：函数与模块 ===
        KnowledgeNode(
            id="functions_basic",
            name="函数定义与调用",
            difficulty=0.3,
            prerequisites=["loops", "conditional_stmt"],
            description="def 关键字、参数传递、返回值",
            tags=["函数", "模块化"],
        ),
        KnowledgeNode(
            id="function_args",
            name="函数参数详解",
            difficulty=0.4,
            prerequisites=["functions_basic"],
            description="位置参数、关键字参数、默认参数、可变参数 (*args, **kwargs)",
            tags=["函数", "参数"],
        ),
        KnowledgeNode(
            id="scope_lifetime",
            name="变量作用域与生命周期",
            difficulty=0.35,
            prerequisites=["functions_basic"],
            description="局部变量、全局变量、LEGB 规则",
            tags=["函数", "作用域"],
        ),
        KnowledgeNode(
            id="lambda_functions",
            name="Lambda 匿名函数",
            difficulty=0.35,
            prerequisites=["functions_basic"],
            description="lambda 表达式的语法与应用场景",
            tags=["函数", "匿名函数"],
        ),
        KnowledgeNode(
            id="modules_packages",
            name="模块与包",
            difficulty=0.35,
            prerequisites=["functions_basic"],
            description="import 语句、标准库、第三方库、包的创建",
            tags=["模块化", "包管理"],
        ),

        # === 第五阶段：文件与异常 ===
        KnowledgeNode(
            id="file_io",
            name="文件读写操作",
            difficulty=0.35,
            prerequisites=["input_output"],
            description="open() 函数、文本/二进制文件、with 语句",
            tags=["文件", "IO"],
        ),
        KnowledgeNode(
            id="exception_handling",
            name="异常处理 (try/except)",
            difficulty=0.35,
            prerequisites=["functions_basic"],
            description="捕获异常、finally 块、自定义异常",
            tags=["异常", "健壮性"],
        ),
        KnowledgeNode(
            id="context_managers",
            name="上下文管理器",
            difficulty=0.45,
            prerequisites=["exception_handling", "file_io"],
            description="理解 with 语句的原理、实现自定义上下文管理器",
            tags=["高级语法", "资源管理"],
        ),

        # === 第六阶段：面向对象编程 ===
        KnowledgeNode(
            id="oop_basics",
            name="类与对象基础",
            difficulty=0.4,
            prerequisites=["functions_basic", "dictionaries"],
            description="class 定义、__init__ 方法、实例属性与方法",
            tags=["OOP", "类"],
        ),
        KnowledgeNode(
            id="inheritance",
            name="继承与多态",
            difficulty=0.5,
            prerequisites=["oop_basics"],
            description="单继承、多继承、方法重写、super() 函数",
            tags=["OOP", "继承"],
        ),
        KnowledgeNode(
            id="encapsulation",
            name="封装与属性访问控制",
            difficulty=0.45,
            prerequisites=["oop_basics"],
            description="私有属性、property 装饰器、getter/setter",
            tags=["OOP", "封装"],
        ),
        KnowledgeNode(
            id="magic_methods",
            name="魔术方法 (Dunder Methods)",
            difficulty=0.5,
            prerequisites=["oop_basics"],
            description="__str__、__repr__、__len__、__add__ 等常用魔术方法",
            tags=["OOP", "高级"],
        ),
        KnowledgeNode(
            id="abstract_classes",
            name="抽象基类 (ABC)",
            difficulty=0.55,
            prerequisites=["inheritance"],
            description="abc 模块、抽象方法、接口设计",
            tags=["OOP", "设计模式"],
        ),

        # === 第七阶段：高级特性 ===
        KnowledgeNode(
            id="decorators",
            name="装饰器",
            difficulty=0.55,
            prerequisites=["functions_basic", "scope_lifetime"],
            description="闭包、装饰器语法、带参数的装饰器、functools.wraps",
            tags=["高级语法", "装饰器"],
        ),
        KnowledgeNode(
            id="generators",
            name="生成器与迭代器",
            difficulty=0.5,
            prerequisites=["functions_basic", "loops"],
            description="yield 关键字、生成器表达式、迭代器协议",
            tags=["高级语法", "生成器"],
        ),
        KnowledgeNode(
            id="functional_programming",
            name="函数式编程工具",
            difficulty=0.5,
            prerequisites=["lambda_functions", "comprehensions"],
            description="map、filter、reduce、itertools 模块",
            tags=["函数式", "高级"],
        ),

        # === 第八阶段：并发与异步 ===
        KnowledgeNode(
            id="threading",
            name="多线程编程",
            difficulty=0.6,
            prerequisites=["functions_basic", "exception_handling"],
            description="threading 模块、线程同步、GIL 的概念",
            tags=["并发", "线程"],
        ),
        KnowledgeNode(
            id="multiprocessing",
            name="多进程编程",
            difficulty=0.65,
            prerequisites=["threading"],
            description="multiprocessing 模块、进程间通信、Pool",
            tags=["并发", "进程"],
        ),
        KnowledgeNode(
            id="asyncio_basics",
            name="异步编程基础 (asyncio)",
            difficulty=0.65,
            prerequisites=["functions_basic", "generators"],
            description="async/await 语法、协程、事件循环",
            tags=["异步", "并发"],
        ),
        KnowledgeNode(
            id="async_advanced",
            name="异步编程进阶",
            difficulty=0.7,
            prerequisites=["asyncio_basics"],
            description="asyncio.gather、任务取消、异步上下文管理器",
            tags=["异步", "高级"],
        ),

        # === 第九阶段：常用标准库与实战 ===
        KnowledgeNode(
            id="collections_module",
            name="collections 模块",
            difficulty=0.45,
            prerequisites=["dictionaries", "lists"],
            description="namedtuple、deque、Counter、defaultdict",
            tags=["标准库", "数据结构"],
        ),
        KnowledgeNode(
            id="json_csv",
            name="JSON 与 CSV 数据处理",
            difficulty=0.4,
            prerequisites=["file_io", "dictionaries"],
            description="json 模块、csv 模块、数据序列化",
            tags=["数据处理", "文件格式"],
        ),
        KnowledgeNode(
            id="regular_expressions",
            name="正则表达式",
            difficulty=0.5,
            prerequisites=["strings_advanced"],
            description="re 模块、模式匹配、分组、替换",
            tags=["文本处理", "正则"],
        ),
        KnowledgeNode(
            id="datetime_module",
            name="日期与时间处理",
            difficulty=0.4,
            prerequisites=["variables_types"],
            description="datetime、time、calendar 模块",
            tags=["标准库", "时间"],
        ),
        KnowledgeNode(
            id="testing_basics",
            name="单元测试基础 (unittest/pytest)",
            difficulty=0.5,
            prerequisites=["functions_basic", "exception_handling"],
            description="编写测试用例、断言、测试夹具",
            tags=["测试", "质量保障"],
        ),
        KnowledgeNode(
            id="virtual_env",
            name="虚拟环境与依赖管理",
            difficulty=0.45,
            prerequisites=["modules_packages"],
            description="venv、pip、requirements.txt、依赖隔离",
            tags=["环境", "包管理"],
        ),

        # === 第十阶段：Web 开发基础（可选方向）===
        KnowledgeNode(
            id="http_basics",
            name="HTTP 协议基础",
            difficulty=0.4,
            prerequisites=["python_intro"],
            description="请求/响应模型、状态码、GET/POST 方法",
            tags=["Web", "网络"],
        ),
        KnowledgeNode(
            id="flask_basics",
            name="Flask Web 框架入门",
            difficulty=0.55,
            prerequisites=["functions_basic", "http_basics", "html_basics"],
            description="路由、模板渲染、请求处理",
            tags=["Web", "框架"],
        ),
        KnowledgeNode(
            id="fastapi_basics",
            name="FastAPI 框架入门",
            difficulty=0.6,
            prerequisites=["functions_basic", "http_basics", "asyncio_basics"],
            description="路径操作、Pydantic 模型、自动文档",
            tags=["Web", "框架", "异步"],
        ),
        KnowledgeNode(
            id="database_sql",
            name="SQL 数据库基础",
            difficulty=0.5,
            prerequisites=["file_io", "dictionaries"],
            description="SQLite、SQL 查询、ORM 概念",
            tags=["数据库", "持久化"],
        ),
        KnowledgeNode(
            id="rest_api",
            name="RESTful API 设计",
            difficulty=0.6,
            prerequisites=["flask_basics", "database_sql"],
            description="API 设计规范、CRUD 操作、身份验证",
            tags=["Web", "API"],
        ),
    ]

    for node in nodes:
        graph.add_node(node)

    logger.info("Python knowledge graph built with %d nodes", len(nodes))
    return graph

