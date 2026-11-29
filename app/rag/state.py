from typing import List , Literal
from typing_extensions import TypedDict
from pydantic import BaseModel , Field
from langchain_core.documents import Document

class RouteDecision(BaseModel):
    route: Literal["kb", "web", "direct", "both"] = Field(
        ...,
        description="Use kb for private knowledge, web for public facts, direct for casual chat, or both when both sources are required.",
    )
    standalone_question: str = Field(..., description="Standalone version of the latest user message, using history only to resolve references.")
    direct_response: str = Field(
        default="",
        description="A brief reply only when route is direct; otherwise an empty string.",
    )
    
# The state of the agent
class AgentState(TypedDict):
    question: str
    current_query: str
    route: Literal["kb", "web", "direct", "both"]
    kb_docs: List [Document]
    web_results: str
    answer: str
    source_used: str
    trace: List[str]
    citations: List[dict]
    history: List[dict[str, str]]
