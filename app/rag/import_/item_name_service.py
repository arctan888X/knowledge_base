import json
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from pymilvus import MilvusClient, DataType

from app.infra.llm.providers import llm_provider
from app.process.import_.agent.state import ImportGraphState
from app.shared.runtime.logger import logger
from app.shared.runtime.load_prompt import load_prompt
from app.rag.import_.config import ITEM_NAME_RECONGNITION_CHUKS_TOP_K
from app.infra.vectorstore.milvus_gateway import milvus_gateway

"""
 1. 获取和校验参数  file_title  chunks
        validate_and_get_data(state:ImportGraphState) -> tuple[str,list[dict[str,Any]]]:
        1.1 获取相关参数 file_title / chunks
        1.2 非空判断 file_title 空 -> 给与一个默认值default_title
        1.3 chunks 非空判断 -> 备份数据读取 chunks.json -> 还为空 -> 异常处理
        1.4 返回结果
     2. 使用chunks作为物料,调用大语言模型进行item_name识别
        call_llm_item_name_recognition(chunks:list[dict[str,Any]],file_title:str) -> str:
        2.1 加载模型的客户端对象(llm/providers)
        2.2 加载提示词和封装提示词Message对象
        2.3 定义调用链chain对象  = 模型 | 输出结果处理器对象
        2.4 执行调用链获取结果
        2.5 执行结果判断,为空,使用file_title进行数据兜底
        2.6 返回结果
     3. 将item_name进行向量化处理[稠密和稀疏]
        前提: 嵌入式模型 -> 文本 -> 向量 <- milvus 存储 | 相似度匹配
        前置1: 下载嵌入式模型 bge-m3 tools/bge-m3download工具
        前置2: 修改.env的配置  本地地址 cpu fp16 = 0
        前置3: 解读了 model/bge_embedding解读了
        前置4: 修改 infra/llm/providers -> 添加生成向量的方法
        知识点: 1. 选择嵌入式模型的原因(4)  2. 嵌入式模型加载方式 接口调用 | 客户端加载方法调用(baai/milvus) 3. cpu还是gpu区别?
               4. 切换成gpu 1.下载gpu依赖 2. 设备cuda:0  3. fp16加速   5. 解读工具类  初始化模型 生成向量[理解milvus csr]  6. 修改infra
        item_name_embedding(item_name:str)->tuple[list,dict]:
        3.1 调用infra生成向量的方法进行item_name向量生成
        3.2 解析出稠密和稀疏向量
        3.3 返回结果
     4. 进行milvus集合的准备和创建  [milvus向量数据库: 库 / 表(集合 collection)]
        prepared_item_name_collection():
        4.1 检查集合是否存在,存在不需要创建直接返回
        4.2 创建集合对应schema
        4.3 创建集合对应index
        4.4 创建集合
        4.5 加载集合
     5. 将item_name插入到向量数据库 [旧数据删除]
        insert_item_name_collection(item_name,稠密,稀疏,file_title):
        5.1 先根据file_title进行数据删除
        5.2 插入新的item_name和file_title
        5.3 日志输出即可
     6. 完善chunks的原数据,将item_name补全
        improve_chunks_item_name(chunks,item_name):
     7. 更新state item_name / chunks
     8. 返回state
"""
def validate_and_get_data(state: ImportGraphState) -> tuple[str, list[dict[str, Any]]]:
    # 1.1 获取相关参数 file_title / chunks
    file_title: str = state.get("file_title")
    chunks: list[dict[str, Any]] = state.get("chunks")
    md_path: str = state.get("md_path")
    # 1.2 非空判断
    if not chunks:
        if md_path and Path(md_path).is_file():
            # （截图1在此处断开）
            # 这里原本应该有从 md_path 同级的 chunks.json 读取数据的代码：
            # chunks = json.loads(Path(md_path).parent.joinpath("chunks.json").read_text(encoding="utf-8"))
            chunks_path = Path(md_path).parent / "chunks.json"

            if chunks_path.is_file():
                try:
                    chunks = json.loads(
                        chunks_path.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"chunks.json格式错误，无法读取：{chunks_path}"
                    ) from exc

                if not isinstance(chunks, list):
                    raise ValueError(
                        f"chunks.json内容不是列表：{chunks_path}"
                    )
            # 如果读取备份文件后，chunks 依然是空的
        if not chunks:
            logger.error(f"chunks没有内容,读取备份文件也没有读取到,业务无法继续,提前终止!!")
            raise ValueError(f"chunks没有内容,读取备份文件也没有读取到,业务无法继续,提前终止!!")
    # 确保 state 中的 chunks 是最新的
    state["chunks"] = chunks
    # 1.3 file_title 非空处理
    if not file_title:
        file_title = "default_title"
    # （截图未显示，但根据你的函数签名，最后必须返回这两个变量）
    return file_title, chunks


def call_llm_item_name_recognition(chunks: list[dict[str, Any]], file_title: str,
                                   ITEM_NAME_RECOGNITION_CHUNKS_TOP_K=None) -> str:
    # 2.1 加载模型的客户端对象(llm/providers)
    llm_client = llm_provider.chat(model=None,json_model=False)
    # 2.2 加载提示词和封装提示词Message对象
    # 2.2.1 凑齐提示词需要的动态字符串 file_title / context = 没有 -> chunks拼接的内容
    # context -> 模型 -> item_name -> parent_title part content  parent_title part content
    context: str = ""
    for chunk in chunks[:ITEM_NAME_RECOGNITION_CHUNKS_TOP_K]:
        context += f"父标题:{chunk.get('parent_title')},第{chunk.get('part')}部分,内容为： {chunk.get('content')}\n"
    recognition_prompt: str = load_prompt(name="item_name_recognition", file_title=file_title, context=context)
    message = HumanMessage(
        content=recognition_prompt)
    # 2.3 定义调用链chain对象 = 模型 | 输出结果处理器对象
    chains = llm_client | StrOutputParser()
    # 2.4 执行调用链获取结果
    item_name: str = chains.invoke([message])
    # 2.5 执行结果判断,为空,使用file_title进行数据兜底
    if not item_name:
        logger.warning(f"没有识别到item_name,给与了file_title对应的默认值:{file_title}")
    item_name = file_title
    # 2.6 返回结果
    return item_name


def item_name_embedding(item_name: str) -> tuple[list, dict]:
    # 3.1 调用infra生成向量的方法进行item_name向量生成
    # todo: 注意需要的列表
    result = llm_provider.generate_infra_embeddings([item_name])
    # 3.2 解析出稠密和稀疏向量
    # result => {"dense":[[1024]], "sparse":[{}]}
    dense_vector = result['dense'][0]
    sparse_vector = result['sparse'][0]
    # 3.3 返回结果
    return dense_vector, sparse_vector


def prepared_item_name_collection():
    # 4.1 检查集合是否存在,存在不需要创建直接返回
    milvus_client: MilvusClient = milvus_gateway.client
    has: bool = milvus_client.has_collection(collection_name=milvus_gateway.item_name_collection)
    if has:
        logger.info(f"{milvus_gateway.item_name_collection}已经存在,无需创建,直接返回!")
        return
    # 4.2 创建集合对应schema
    schema = milvus_client.create_schema(
        auto_id=True,
        enable_dynamic_field=True,
    )
    # schema添加字段 item_name -> pk file_title item_name dense_vector sparse_vector
    # datatype= pymilvus_DataType.类型
    # schema.add_field(field_name="age", datatype=DataType.INT64, nullable=True, default_value=18)
    schema.add_field(field_name="pk", datatype=DataType.INT64, nullable=False, is_primary=True)
    schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=600)
    schema.add_field(field_name="item_name", datatype=DataType.VARCHAR, max_length=600)
    # 稠密向量 -> [] -> 元素类型 -> FP32 | FP16 (cpu/gpu) || 使用dim 参数指定密集向量的维度。(嵌入式模型)
    schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

    # 4.3 创建集合对应index
    index_params = milvus_client.prepare_index_params()
    # 稠密
    index_params.add_index(
        field_name="dense_vector",  # 给哪个字段的字段名字
        index_type="HNSW",          # 索引类型 FLAT 蛮力全局检索,召回率100% 慢 | 准
                                    #          IVF_FLAT 将数据分类,每类有一个中心点,先找中心点所在类,类中进行检索 快 / 精度少差
                                    #          HNSW 逐层向下精准定位 效率高于FLAT 精度高于IVF_FLAT
        index_name="dense_vector_index", # 索引名字 [可选]
        metric_type="COSINE",            # 向量场相似度计算方式 稠密: [cosine] ip L2 稀疏: [ip] / bm25
        index_params={
            # 索引的额外参数
            "M": 64,            # 每个点最大连接的邻居的数量
            "efConstruction": 100 # 从多少个点中选出邻居的数量
        }
    )

    # 稀疏
    index_params.add_index(
        field_name="sparse_vector",
        index_type="SPARSE_INVERTED_INDEX",  # 稀疏倒排索引 从 数据->向量 倒过来 向量坐标关联数据 每次查询时候,先定位坐标关联的数据集合! 在进行集合内...
        index_name="sparse_vector_index",
        metric_type="IP",
        index_params={
            "inverted_index_algo": "SINDI"  # IP提高检索效率的方式
        }
    )
    # 4.4 创建集合
    milvus_client.create_collection(
        collection_name=milvus_gateway.item_name_collection,
        schema=schema,
        index_params=index_params
    )
    # 4.5 加载集合 从磁盘 加载到内存
    milvus_client.load_collection(
        collection_name=milvus_gateway.item_name_collection
    )


def insert_item_name_collection(item_name, dense_vector, sparse_vector, file_title):
    milvus_client: MilvusClient = milvus_gateway.client

    # 5.1 先根据file_title进行数据删除
    result = milvus_client.delete(
        collection_name=milvus_gateway.item_name_collection,
        # {file_title}“这是一个纯文本字符串（String），不是列名，必须加加上单引号。代码生成的字符串是这样的：
        filter=f"file_title == '{file_title}'"
    )
    logger.debug(f"已经完成数据删除,删除数据条数为:{result.get('delete_count')}")
    # 5.2 插入新的item_name和file_title
    data: dict = {
        "file_title": file_title,
        "item_name": item_name,
        "dense_vector": dense_vector,
        "sparse_vector": sparse_vector
    }
    insert_result = milvus_client.insert(
        collection_name=milvus_gateway.item_name_collection,
        data=[data]  # 支持批量插入 [{}] 支持单条查询 {}
    )
    logger.info(f"完成{item_name}数据插入,影响条数为:{insert_result.get('insert_count')}")


def improve_chunks_item_name(chunks, item_name):
    for chunk in chunks:
        chunk['item_name'] = item_name

def recognize_and_index_item_name(state: ImportGraphState) -> ImportGraphState:
    # 1. 获取数据和校验
    file_title, chunks = validate_and_get_data(state)
    # 2. 调用模型识别item_name
    item_name: str = call_llm_item_name_recognition(chunks, file_title)
    # 3. item_name 进行向量化
    dense_vector, sparse_vector = item_name_embedding(item_name)
    # 4. 准备存储item_name的集合
    prepared_item_name_collection()
    # 5. 数据删除和插入
    insert_item_name_collection(item_name, dense_vector, sparse_vector, file_title)
    # 6. 完善... (截图在此处截断)
    improve_chunks_item_name(chunks, item_name)
    # 7. 更新state item_name chunks
    state['item_name'] = item_name
    state['chunks']    = chunks
    # 8. 返回结果
    return state

