에이전트•도구•로직을 묶는 동적 pipeline 설계 도구 

* LangChain보다 한 단계 낮다 (추상화 단계가) <br>
: create_agent도 내부적으로 LangGraph 위에서 작동 <br>
-> 자유도가 높다 (여러 단계로 분리 된 워크플로우, 코드 기반 분기 (LLM 판단 외), 상태 누적•복원•되돌리기) <br>

## 동적 Pipeline 설계 (2-layer)   
1. State 정의 : DB 
2. Graph 정의 : 로직('Node')/흐름('Edge')  
3. Graph-State 연결  

<img width="530" height="172" alt="image" src="https://github.com/user-attachments/assets/7beacc51-3ee2-43c5-828f-b53818d8784c" />

> 노드 간 직접 인자 전달 없음. 모두 State에 쓰고 읽는다 

* 설계 단계 
1) State 정의 : DB
2) Node(Function) 설정: 기능 정의 (***) 
3) 그래프 초기화 : 아무것도 없는 백지 Graph -> StateGraph(State)
4) 노드•엣지 추가
5) compile (그래프 완성) 
6) 실행

* 그래프<br>
-Node : 기능 = 함수로 정의할 수 있는 모든 것<br>
-Edge : 흐름 <br>

```python
from typing import TypedDict, Annotated
from operator import add
from langgraph.graph import StateGraph, START, END

# 1. State 정의 — DB 설계
class State(TypedDict):
  messages: Annotated[list, add]
  count: int

# 2. Node 설정 — 기능 설계
def greet(state: State):  # input으로 State 무조건 넣어줘야함 ! 
  return {"messages": ["안녕하세요!"], "count": 1}  # return 도 무조건 dict 로 ! 

def farewell(state: State):
  return {"messages": ["다음에 또 봐요."], "count": 1}

# 3. 그래프 초기화 — 빈 깡통 (State 와 연결)
builder = StateGraph(State)

# 4. 노드·엣지 추가 — 조립
builder.add_node("greet", greet)
builder.add_node("farewell", farewell)
builder.add_edge(START, "greet")
builder.add_edge("greet", "farewell")
builder.add_edge("farewell", END)

# 5. 컴파일 — 실행 가능 객체화
graph = builder.compile()

```

## 