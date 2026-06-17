# LangGraph
에이전트•도구•로직을 묶는 동적 pipeline 설계 도구 

* LangChain보다 한 단계 낮다 (추상화 단계가) <br>
: create_agent도 내부적으로 LangGraph 위에서 작동 <br>
-> 자유도가 높다 (여러 단계로 분리 된 워크플로우, 코드 기반 분기 (LLM 판단 외), 상태 누적•복원•되돌리기) <br>

## State•Node•Edge
동적 Pipeline 설계 (2-layer)   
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
5) 그래프 완성 : compile() 
6) 실행 : invoke(), stream() 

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


> Node로 LLM 포함하기 
```python
# 1. State 정의
class ChatState(TypedDict):
    question: str
    answer: str

# 2. Node 정의 — 노드 안에서 LLM 호출
def ask_llm(state: ChatState):
    response = model.invoke(state["question"])
    return {"answer": response.content}

# 3~5. 조립 → 컴파일
builder = StateGraph(ChatState)
builder.add_node("chat", ask_llm)
builder.add_edge(START, "chat")
builder.add_edge("chat", END)
graph = builder.compile()

# 6. 실행
print(graph.invoke({"question": "사과는 영어로 무엇인가요? 한 단어로 답해 주세요."})["answer"])

# 그래프 구조 확인
Image(graph.get_graph().draw_mermaid_png())
```

### State 
#### Reducer
노드가 반환한 값은 기본적으로 덮어쓰기지만, 대화 메시지처럼 누적해야는 경우도 有 

> Annotated[타입, reducer] : 값을 어떻게 병합할지 지정 ("이 필드는 이렇게 합쳐라") 

*  Node 가 반환한 값은 바로 State에 들어가지 않음 
: Reducer 함수를 거쳐 어떻게 합칠지 결정된다. 
1) 덮어쓰기 : 일반 변수로 (default) 
2) 추가 : Annotated[list, add] 
3) 합산 : Annotated[int, add] 
4) 메세지 누적: Annotated[list, add_messages] 
5) 커스텀 : Annotated[list, lambda o, n: keep_latest_n(o, n, 5)] 
<br> 

```python
from typing import Annotated
from operator import add

# 1. State 정의 — count에 add reducer를 붙인다 (← 위 셀과 유일한 차이)
class AccumulateState(TypedDict):
    count: Annotated[int, add]

# 2. Node 정의 — 위와 똑같이 5를 반환한다
def add_five(state: AccumulateState):
    return {"count": 5}

# 3~5. 조립 → 컴파일
builder = StateGraph(AccumulateState)
builder.add_node("add5", add_five)
builder.add_edge(START, "add5")
builder.add_edge("add5", END)
graph = builder.compile()

# 6. 실행 — 시작값 10에 5를 반환하면? → 더해서 15
print(graph.invoke({"count": 10}))   # {'count': 15}

# 그래프 구조 확인
Image(graph.get_graph().draw_mermaid_png())
```

=> **MessageState**: messages 필드와 누적 동작이 자동 

<br>

> MessagesState: 메세지를 누적하는 가장 흔한 State (LangGraph가 미리 정의해 둔 표준)

상속만 하면 messages 필드와 누적 동작이 자동 <br>
ㄴ 핵심 : 내부적으로 'messages: Annotated[list, add_messages]' 사용 <br>
-> 별도 머지 로직 없이 메시지가 시간순으로 쌓이는 표준 패턴  <br>
: 단순 문자열 X, 메시지 객체 (HumanMessage, AIMessage)

```python
from langgraph.graph import MessagesState

# 1. State — MessagesState 상속 (messages 필드와 누적 동작이 자동 포함)
class BotState(MessagesState):
    pass

# 2. Node — 누적된 messages 전체를 모델에 전달하고, 답변을 messages에 추가
def chatbot(state: BotState):
    return {"messages": [model.invoke(state["messages"])]}

# 3~5. 조립
builder = StateGraph(BotState)
builder.add_node("bot", chatbot)
builder.add_edge(START, "bot")
builder.add_edge("bot", END)
graph = builder.compile()

# 6. 실행 — 입력 메시지와 답변이 messages에 함께 쌓인다
out = graph.invoke({"messages": [{"role": "user", "content": "안녕하세요, 제 이름은 지수입니다."}]})
for m in out["messages"]:
    print(type(m).__name__, ":", m.content)

# 그래프 구조 확인
Image(graph.get_graph().draw_mermaid_png())

"""
HumanMessage : 안녕하세요, 제 이름은 지수입니다.
AIMessage : 안녕하세요, 지수님! 만나서 반갑습니다. 어떻게 도와드릴까요?
"""
```

* type(m).__name__ : 메시지 종류
* m.content : 메시지 내용 

<br>
<br>

### Node 
기능, 함수 그 자체 

> Node의 입출력 계약: "무조건 State로부터 입출력" 
* 입력 : State 전체
```python
def my_node(state: State):
    # State 의 변수들에 접근
    msgs = state["messages"]
    count = state["count"]
    ..
```
* 출력 : 딕셔너리 (변경할 필드만)
```python
def my_node(state: State):
    ...
    return {
        "messages": [new_message],
        "count": count + 1,
    
```


### Edge 
어떤 노드 다음에 어떤 노드로 가는지 
->  add_edge(from, to) 와 START / END 로 정의
```python
from langgraph.graph import START, END
builder = StateGraph(State)
builder.add_node("call_model", call_model)
builder.add_edge(START, "call_model")
builder.add_edge("call_model", END)
```


### 시각화 (Mermaid) 
```python
from IPython.display import Image
Image(
    graph.get_graph().draw_mermaid_png()
)
# 또는 파일로 저장
png_bytes = graph.get_graph().draw_mermaid_png()
with open("graph.png", "wb") as f:
    f.write(png_bytes
```

## 분기 




 