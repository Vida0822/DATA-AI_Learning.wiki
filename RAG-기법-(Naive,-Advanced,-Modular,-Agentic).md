LLM의 한계 
: 사내 문서를 알지 못함 <br>
-> 필요한 지식을 프롬포트에 입력해서 넣어줘야 함 <br> 
=> RAG = Retrieve(검색), Augment(증강), Generation(생성) 

> RAG의 진화 
1. Naive RAG : 검색->생성
2. Advanced RAG : 품질 기법
3. Modular: 재구성
4. Agentic: 스스로 판단 

<br><br>

## RAG PipeLine (Naive RAG) 

<img width="560" height="547" alt="image" src="https://github.com/user-attachments/assets/2819b795-0e1d-4794-836b-faca489d4126" />

<br>

#### Indexing 
= Data Loading -> Chunking -> Embedding -> Storing 
#### Retrieval & Generation 
= Query -> Embedding -> Retrieval -> Top-K Chunks -> LLM -> Response


### 로딩 (Loading) 
문서를 읽어 LangChain의 Document(내용 page_content + 출처 metadata)로 만든다. 

```python
from langchain_core.documents import Document

# 문서를 읽어 Document로 만든다 (page_content = 내용, metadata = 출처 등)
text = open("spacex_ipo_2026_report.txt", encoding="utf-8").read()
docs = [Document(page_content=text, metadata={"source": "spacex_ipo_2026_report.txt"})]

print(f"문서 {len(docs)}개, 길이 {len(docs[0].page_content)}자")
print("metadata:", docs[0].metadata)

"""
문서 1개, 길이 1871자
metadata: {'source': 'spacex_ipo_2026_report.txt'}
"""
```

<br> 

### 청킹 (Chunking)
> 긴 문서를 그대로 임베딩하면 의미가 뭉뚱그려지고 검색 단위도 너무 커짐. 
> => 의미 단위의 적당한 크기로 청크를 나눠야함 

* chunk_size: 한 청크의 길이 -> 청크가 너무 크면 무관한 내용까지 딸려오고, 너무 작으면 맥락이 끊긴다
* chunk_overlap : 이웃 청크와 겹치는 부분 -> 경계에서 맥락이 잘리지 않게 한다 

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
chunks = splitter.split_documents(docs)

print(f"청크 {len(chunks)}개")
print("--- 첫 청크 ---")
print(chunks[0].page_content)

"""
청크 9개
--- 첫 청크 ---
SpaceX 2026 기업공개(IPO) 종합 리포트

작성 목적: 본 문서는 RAG 실습용 자료로, 2026년 6월 공개 보도를 바탕으로 정리한 SpaceX 상장 리포트다.

1. 개요
스페이스엑스(SpaceX)는 2026년 6월 12일 나스닥(Nasdaq)에 정식 상장했다. 종목 티커는 SPCX이다. 공모가는 2026년 6월 11일에 확정됐으며, 이 상장은 역사상 최대 규모의 기업공개로 기록됐다. 일론 머스크가 이끄는 이 우주 기업은 상장을 통해 약 750억 달러를 조달했다.
"""
```
=> 이 단계에선 각 Chunk가 Text임 

<br>

### 임베딩 (Embedding) 

검색을 위해 텍스트의 의미를 숫자 벡터로 바꾸는 것. 의미가 비슷하면 벡터도 가깝다. 

<img width="653" height="370" alt="image" src="https://github.com/user-attachments/assets/85418377-1e4f-41f9-89b3-e1ddac27d6ea" />

#### 코사인 유사도 
두 벡터가 이루는 각도로 의미의 유사도를 잰다. 방향이 비슷할수록 1에 가깝다. 
-> 크기가 아니라 방향을 보므로, 문장 길이에 덜 휘둘린다. 

#### 검색 
= '질문 벡터와 코사인이 가장 높은 청크' 를 고르는 것 
* 같은 의미 -> 코사인 = 0.9
>     무관  -> 코사인 = 0.1 


#### 임베딩 모델 
이 벡터를 만드는 모델 

```python
from langchain_openai import OpenAIEmbeddings
import numpy as np

def cosine(a, b):
    a, b = np.array(a), np.array(b)
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

v_q = embeddings.embed_query("SpaceX 공모가가 얼마야?")
v_related = embeddings.embed_query("SpaceX는 주당 135달러에 상장했다.")
v_unrelated = embeddings.embed_query("오늘 점심은 김치찌개를 먹었다.")

print("벡터 차원:", len(v_q))
print("관련 문장 유사도:", round(cosine(v_q, v_related), 3))
print("무관 문장 유사도:", round(cosine(v_q, v_unrelated), 3))

"""
벡터 차원: 1536
관련 문장 유사도: 0.582
무관 문장 유사도: 0.04
"""
```

<br>

### Vector DB
임베딩된 청크를 벡터DB에 저장한다. 
<img width="674" height="276" alt="image" src="https://github.com/user-attachments/assets/50b413ee-ba16-4e39-acf1-831daba2853c" />

```python
from langchain_community.vectorstores import FAISS

# 청크들을 임베딩해 FAISS 인덱스로 만든다 (지식베이스 구축)
vectorstore = FAISS.from_documents(chunks, embeddings)
print("벡터DB에 저장된 청크 수:", vectorstore.index.ntotal)
```
```python
# 인덱스를 디스크에 저장하고 다시 불러오기 (매번 재구축하지 않아도 됨)
vectorstore.save_local("faiss_spacex")
loaded = FAISS.load_local("faiss_spacex", embeddings,
                          allow_dangerous_deserialization=True)  # 직접 만든 인덱스라 허용
print("불러온 청크 수:", loaded.index.ntotal)
```

<br> 

### 검색기 (Retriever) 
질문을 임베딩해, 벡터 DB에서 가장 가까운 top-k 청크를 돌려준다. 
* k = 가져올 청크 수, 너무 적으면 누락&너무 많으면 노이즈 
* 점수(score)나 메타데이터로 결과를 더 거를 수 있다

> (중요!) Vector DB가 검색기 역할도 한다. 

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)

prompt = ChatPromptTemplate.from_messages([
    ("system", "너는 문서 기반 비서다. 아래 문서 내용만 근거로 답하고, 문서에 없으면 '문서에 없습니다'라고 말해라.\n\n[문서]\n{context}"),
    ("human", "{question}"),
])

# 검색 → 근거 주입 → 생성 (LCEL 한 줄기)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | model | StrOutputParser()
)
print("RAG 체인 준비 완료")
```
```python
# 아까 RAG 없이 못 맞힌 '같은 질문' — 이번엔 RAG로
print(rag_chain.invoke("SpaceX 2026 상장의 공모가(주당 가격)와 첫날 종가, 티커를 알려줘."))

"""
SpaceX 2026 상장의 공모가는 주당 135달러였으며, 첫날 종가는 160.95달러였습니다. 티커는 SPCX입니다.
"""
```


<br><br> 

## Advanced RAG
### Multi-Query Retriever
LLM이 질문을 N개로 변형 

; 원래 질문 "휴가 며칠?" 한 개로만 검색하면, 표현이 다른 자료 ("연차", "베케이션") 누락 가능. LLM 에게 질문을 N 개로 다시 써달라고 하고, 각각 검색 해 결과를 합친다

```bash
원래 질문: "휴가 며칠?"
   ↓ LLM 이 변형
1. "정규직 연차는 며칠인가요?"
2. "휴가·연차 일수가 어떻게 되죠?"
3. "베케이션 정책이 어떻게 됩니까?"
   ↓ 각각 의미 검색
   ↓ 결과 합치고 중복 제거→ 더 풍부한 후
```

> MultiQueryRetriever

```python
q = '한국은행 기준금리 인하 영향'

base_retriever = vectorstore.as_retriever(search_kwargs={'k': 3})
```

* 객체 정의 
```python
# LLM 으로 질문을 N 개로 변형해 각각 검색
from langchain_classic.retrievers.multi_query import MultiQueryRetriever

mq_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=model,
)
print(type(mq_retriever).__name__)

"""
MultiQueryRetriever
"""
```

* 호출 
```python
results_mq = mq_retriever.invoke(q)

# 비교 — 기본 vs Multi-Query 의 *반환 청크 페이지* 차이
base_pages = set(r.metadata.get('page') for r in results_base)
mq_pages   = set(r.metadata.get('page') for r in results_mq)
print(f'기본       페이지: {sorted(base_pages)}')
print(f'Multi-Query 페이지: {sorted(mq_pages)}')
print(f'  추가로 잡힌    : {sorted(mq_pages - base_pages)}')

"""
기본       페이지: [31, 36, 81]
Multi-Query 페이지: [21, 31, 36, 77, 79, 81, 86]
  추가로 잡힌    : [21, 77, 79, 86]
"""
```

<br><br>

### BM25
전통적 키워드 검색 점수 알고리즘. 글자가 정확히 같은 청크를 우선 시

* 의미 검색, 즉 벡터 기반 검색은 비슷한 의미에 강하지만, 제품번호•법령조항 같은 정확 키워드엔 약함 <br> 
-> 이거 보완 ! 

> BM25Retriever

```python
# BM25 — 임베딩 X. 청크 리스트만 있으면 즉시 retriever 가능
from langchain_community.retrievers import BM25Retriever

bm25 = BM25Retriever.from_documents(chunks)
bm25.k = 3
print(type(bm25).__name__)

"""
BM25 Top 1: page 46, 33 
물가 
2-9. 소비자물가 상승률은 1월중 석유류가격 상승률이 큰 폭 낮아지고 농축수산
물가격 오름세...
BM25 Top 2: page 11, < 요약 6/8 > 
6  
  
전망의 리스크 
 
 향후 성장 전망경로에는 반도체 경기, 글로벌 통상환...
BM25 Top 3: page 47, 34 
2-11. 금년중 소비자물가 상승률은 일부 품목전자기기·보험료 등의 비용상승 압력 등으로 11월
전망...
"""
```python
# 둘 비교 — 페이지 set
bm_pages  = set(r.metadata.get('page') for r in results_bm)
vec_pages = set(r.metadata.get('page') for r in results_vec)
print('BM25   :', sorted(bm_pages))
print('Vector :', sorted(vec_pages))
print('BM25 만:', sorted(bm_pages - vec_pages))
print('Vec 만 :', sorted(vec_pages - bm_pages))

"""
BM25   : [11, 46, 47]
Vector : [60, 63, 91]
BM25 만: [11, 46, 47]
Vec 만 : [60, 63, 91]
"""
```

=> 임베딩 호출 없음 <-> vectorstore 필요 없음 => 비용•지연 X
* 오프라인 인덱스 : 청크 리스트만 있으면 바로 사용 가능 


<br><br> 

### Hybrid Search
* 의미 검색 (Vector) — 표현 변형에 강함
* 키워드 검색 (BM25) — 정확 키워드에 강함

=> 둘의 결과를 weighted 결합 → 두 약점 보완


> EnsembleRetriever
```python
# Vector retriever (의미) + BM25 (키워드) 를 가중치로 결합
from langchain_classic.retrievers import EnsembleRetriever

vector_r = vectorstore.as_retriever(search_kwargs={'k': 5})
bm25_r = BM25Retriever.from_documents(chunks); bm25_r.k = 5

hybrid = EnsembleRetriever(
    retrievers=[vector_r, bm25_r],
    weights=[0.7, 0.3],   # 의미 0.7, 키워드 0.3 - 데이터·도메인에 따라 조정 (보통 의미 0.5~0.7).
)
print(type(hybrid).__name__)
```

<br><br> 

### Re-ranking 
후보를 정밀 점수로 다시 줄 세움 

**아이디어**
검색 결과 Top-K 가 늘 순위대로 정확한 건 아님. 살짝 비슷한 청크가 위에 올 때도 있음.
→ 일단 후보를 넉넉히 가져온 뒤 (예: 20 개), 별도 모델로 정밀 점수를 매겨 재정렬

> Cross-Encoder Reranker

```python
# 크로스인코더 리랭커 다운로드 (다국어 — 한국어 지원). 처음 1회 모델을 받는다.
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

reranker = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
print('리랭커 준비')

# 1) Hybrid 로 후보 *넉넉히* 가져옴 — 예: 10 개
vector_r10 = vectorstore.as_retriever(search_kwargs={'k': 10})
bm25_r10 = BM25Retriever.from_documents(chunks); bm25_r10.k = 10
hybrid10 = EnsembleRetriever(retrievers=[vector_r10, bm25_r10], weights=[0.7, 0.3])

q = '한국은행 기준금리 인하 영향'
candidates = hybrid10.invoke(q)
print(f'1차 후보: {len(candidates)} 개')
for i, r in enumerate(candidates[:5], 1):
    print(f'  Top {i}: page {r.metadata.get("page")}, {r.page_content[:60]}...')

# 2) Cross-Encoder Rerank — (질문, 후보문) 쌍마다 점수 매겨 재정렬
scores = reranker.score([(q, c.page_content) for c in candidates])          # 각 쌍의 관련도 점수
ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)   # 점수 내림차순 정렬

print('Rerank Top-3:')
for d, s in ranked[:3]:
    print(f'  score {s:.4f} page {d.metadata.get("page")}: {d.page_content[:80]}...')

# 비교 — 1차 (Hybrid) vs Rerank 후 Top-3 페이지
hybrid_top3_pages = [c.metadata.get('page') for c in candidates[:3]]
rerank_top3_pages = [d.metadata.get('page') for d, s in ranked[:3]]
print(f'Hybrid 만 Top-3 page : {hybrid_top3_pages}')
print(f'Rerank 후 Top-3 page : {rerank_top3_pages}')
```


<br><br> 

## 'Modular RAG' 
: 기술이 따로 있는게 아니라, 모듈 형식의 디자인 패턴을 의미 
1) 3요소인 Retrieve(검색), Augment(증강), Generation(생성)을 
2) 모듈 형태로 다 쪼개서
3) LLM based Application 적용 할 때, 
4) 선형 (R->A->G)이 아닌 분기•반복 가능한 유연한 그래프 형태로 만드는 것 (자유롭게 재구성) 
5) 필요 시 분기, 반복, 라우팅, 융합, 메모리, 재정렬 모듈도 추가 

=> 이 전체 형태 자체를 '모듈러 하다~'
<img width="519" height="599" alt="image" src="https://github.com/user-attachments/assets/74e2d3f3-7bd7-4215-a05f-c709e68e458f" />

* 필요 기술 
1) RAG 
2) LangGraph
3) LangChain 

### 1) Naive RAG 
retrieve → generate

```python
from typing import TypedDict, List
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from IPython.display import Image

# State — 이 구현체가 공유할 데이터
class NaiveState(TypedDict):
    question: str
    documents: List[Document]
    generation: str

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 노드 2개: 검색 → 생성
def retrieve(state: NaiveState):
    return {"documents": retriever.invoke(state["question"])} # retriever.invoke() -> return chunk = 객체 'Document'

def generate(state: NaiveState):
    context = "\n\n".join(d.page_content for d in state["documents"])
    ans = llm.invoke(f"아래 컨텍스트만 근거로 답해.\n\n[컨텍스트]\n{context}\n\n[질문] {state['question']}").content
    return {"generation": ans}

# 그래프: 한 방향 (Linear)
builder = StateGraph(NaiveState)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
graph = builder.compile()

Image(graph.get_graph().draw_mermaid_png())   # 구조 확인
```
<img width="109" height="333" alt="image" src="https://github.com/user-attachments/assets/f7d0d796-a96d-4298-877a-f6317c136ad6" />

<br><br> 


### 2) Advanced RAG (리랭크) 
retrieve(k=5) → rerank(top 3) → generate

```python
# 크로스인코더 리랭커 다운로드 (다국어 — 한국어 지원). 처음 1회 모델을 받는다.
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
reranker = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")

class AdvState(TypedDict):
    question: str
    documents: List[Document]
    generation: str

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})   # 일부러 많이 뽑고

def retrieve(state: AdvState):
    return {"documents": retriever.invoke(state["question"])}

def rerank(state: AdvState):
    q, docs = state["question"], state["documents"]
    scores = reranker.score([(q, d.page_content) for d in docs])   # 질문-문서 쌍 점수
    ranked = [d for d, s in sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)]
    print("  [리랭크 상위3]", [d.page_content[:18] for d in ranked[:3]])
    return {"documents": ranked[:3]}                                # 상위 3개만 남김

def generate(state: AdvState):
    context = "\n\n".join(d.page_content for d in state["documents"])
    return {"generation": llm.invoke(f"아래 컨텍스트만 근거로 답해.\n\n[컨텍스트]\n{context}\n\n[질문] {state['question']}").content}

# 그래프: retrieve → rerank → generate
builder = StateGraph(AdvState)
builder.add_node("retrieve", retrieve)
builder.add_node("rerank", rerank)
builder.add_node("generate", generate)
builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "rerank")
builder.add_edge("rerank", "generate")
builder.add_edge("generate", END)
graph = builder.compile()

Image(graph.get_graph().draw_mermaid_png())   # 구조 확인
```
<img width="109" height="432" alt="image" src="https://github.com/user-attachments/assets/53775e7c-642c-420c-b74a-2b13d9b3685e" />
