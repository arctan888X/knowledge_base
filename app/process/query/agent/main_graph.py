from langgraph.graph import StateGraph, END

from app.process.query.agent.nodes.node_answer_output import node_answer_output
from app.process.query.agent.nodes.node_item_name_confirm import node_item_name_confirm
from app.process.query.agent.nodes.node_rerank import node_rerank
from app.process.query.agent.nodes.node_rrf import node_rrf
from app.process.query.agent.nodes.node_search_embedding import node_search_embedding
from app.process.query.agent.nodes.node_search_embedding_hyde import node_search_embedding_hyde
from app.process.query.agent.nodes.node_web_search_mcp import node_web_search_mcp
from app.process.query.agent.state import QueryGraphState
from app.shared.runtime.logger import logger

# 1. 创建图构建对象
query_graph_builder = StateGraph(state_schema=QueryGraphState)

# 2.添加图节点
query_graph_builder.add_node(node_item_name_confirm)
query_graph_builder.add_node(node_search_embedding)
query_graph_builder.add_node(node_search_embedding_hyde)
query_graph_builder.add_node(node_web_search_mcp)
query_graph_builder.add_node(node_rrf)
query_graph_builder.add_node(node_rerank)
query_graph_builder.add_node(node_answer_output)

# 3.添加图的边（静态边/条件边）
# 起始边
query_graph_builder.set_entry_point("node_item_name_confirm")
# 条件边 item_names是否存在
def after_node_item_name_confirm(state:QueryGraphState):
    if not state.get("item_names"):
        logger.info(f"没有识别到明确的item_names,也无法继续，提前终止！！")
        # 不存在
        return "node_answer_output"
    else:
        # 存在
        logger.info(f"识别到明确的item_names:{state.get('item_names')},正常进行多路并行检索")
        return "node_search_embedding","node_search_embedding_hyde","node_web_search_mcp"
# 优势1：静态测试的时候明确输出多种可能性的图结构！
# (在这个字典里，明明白白写了 4 个键值对，所以在图编译时，LangGraph 的底层代码或静态检查工具就能直接解析出：从 node_item_name_confirm 出发，有可能通往 END、node_search_embedding 等 4 个不同的地方。)
# 优势2：条件边返回的值不等于目标节点名，可以在此处进行映射！
path_map: dict = {
    "node_answer_output":"node_answer_output",
    "node_search_embedding": "node_search_embedding",
    "node_search_embedding_hyde": "node_search_embedding_hyde",
    "node_web_search_mcp": "node_web_search_mcp"
}

query_graph_builder.add_conditional_edges("node_item_name_confirm",after_node_item_name_confirm,path_map)
# 静态边
query_graph_builder.add_edge(start_key="node_search_embedding", end_key="node_rrf")
query_graph_builder.add_edge(start_key="node_search_embedding_hyde", end_key="node_rrf")
query_graph_builder.add_edge(start_key="node_web_search_mcp", end_key="node_rrf")
query_graph_builder.add_edge(start_key="node_rrf", end_key="node_rerank")
query_graph_builder.add_edge(start_key="node_rerank", end_key="node_answer_output")
query_graph_builder.add_edge(start_key="node_answer_output", end_key=END)

# 4. 编译图对象
query_graph_app = query_graph_builder.compile()