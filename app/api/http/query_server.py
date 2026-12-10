from fastapi import FastAPI, BackgroundTasks
from fastapi.responses import FileResponse
from mimetypes import guess_type

from sse_starlette import EventSourceResponse

from app.api.schema.query_schema import QueryAsyncResponse, QueryRequest, QueryResponse
from app.process.query.agent.main_graph import query_graph_app
from app.process.query.agent.state import QueryGraphState, create_query_default_state
from app.shared.runtime.logger import logger, PROJECT_ROOT
from pathlib import Path
from fastapi.requests import Request
from app.shared.utils.sse_utils import sse_generator,push_to_session,SSEEvent,create_sse_queue
from app.shared.utils.task_utils import update_task_status, TASK_STATUS_PENDING, TASK_STATUS_FAILED, \
    TASK_STATUS_COMPLETED, TASK_STATUS_PROCESSING, clear_task

app = FastAPI(description="查询模块的接口")

# 接口1
@app.get("/html")
def return_chat_html():
    html_path_obj:Path = PROJECT_ROOT / "app" / "resources" / "html" / "chat.html"
    return FileResponse(
        # filename=,下载头
        path=str(html_path_obj),
        media_type=guess_type(html_path_obj.name)[0]
    )

#接口2 状态检查
@app.get("/health")
def health():
    return {
        "code":0
    }

# 接口3：流失接口
@app.get("/stream/{session_id}")
def stream(session_id:str,request:Request):
    return EventSourceResponse(
        sse_generator(session_id,request)
    )

# 接口4 问题触发接口(异步/同步)

def invoke_query_graph(session_id:str,original_query:str,is_stream:bool):
    # 1. 准备state数据 [session_id,original_query,history = 省略]
    state: QueryGraphState = create_query_default_state(session_id=session_id,
                                                        original_query=original_query,
                                                        is_stream=is_stream)
    # 2. 动态执行(动态执行)
    try:
        # 任务的开始状态 task_utils
        update_task_status(session_id, TASK_STATUS_PROCESSING,is_stream)
        result = query_graph_app.invoke(state)
        # 任务的成功状态 task_utils
        update_task_status(session_id,TASK_STATUS_COMPLETED,is_stream)

        if is_stream:
            push_to_session(session_id,SSEEvent.FINAL,{"answer":result.get("answer"),
                                                       "status":"completed",
                                                       "image_urls":result.get("image_urls")
                                                       })
    except Exception as e:
        # 任务的失败状态 task_utils
        update_task_status(session_id,TASK_STATUS_FAILED,is_stream)
        logger.exception(f"查询任务发生异常，异常信息为：{str(e)}")
        if is_stream:
            # {“error":"错误信息”}
            push_to_session(session_id,SSEEvent.ERROR,{"error":f"异常信息为{str(e)}"})

@app.post("/query")
def query(tasks:BackgroundTasks,query:QueryRequest):
    # 本质就是执行查询图[异步/同步】
    # 1.先获取参数[session_id/original_query/is_stream]
    session_id = query.session_id
    original_query = query.query
    is_stream      = query.is_stream

    # 清空task_utils
    clear_task(session_id)

    # 2.判断is_stream是否是异步
    if is_stream:
        # todo:问题1解决
        create_sse_queue(session_id)
        # 是  -> tasks.add()
        tasks.add_task(invoke_query_graph,session_id=session_id,original_query=original_query,is_stream=is_stream)
        # return QueryAsyncResponse
        return QueryAsyncResponse(
            message=f"f{session_id}任务开始查询中...",
            session_id = session_id
        )
    else:
        # 不是 调用方法
        invoke_query_graph(session_id=session_id,original_query=original_query,is_stream=is_stream)
        # return QueryResponse
        return QueryResponse(
            message=f"{session_id}已经处理完毕了！",
            session_id=session_id,
            answer="",
            done_list=[],
            image_urls=[]
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=8001)
