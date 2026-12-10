from pydantic import BaseModel

class QueryRequest(BaseModel):
    query:str
    session_id:str
    is_stream:bool

class QueryAsyncResponse(BaseModel):
    message:str
    session_id:str

class QueryResponse(BaseModel):
    message: str
    session_id:str
    answer:str
    done_list:list[str]
    image_urls:list[str]