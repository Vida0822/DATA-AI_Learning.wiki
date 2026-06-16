LLM 을 갖고 뭔갈 만들건데 (ex. RAG, AGent), 그걸 만드는 수단 
(다른 수단도 있음 ex. Langraph) 

> 부품(prompt, Model Parser) -> LCEL 체인 (파이프로 연결) -> 메모리 (대화 기억) -> 도구 (외부 기능) -> 에이전트 (스스로 도구 선택) 

<br><br>

## LLM (Large Language Model) 
LLM : 언어 생성 - open ai (vs 언어 이해: google)  
ㄴ 우리가 통상 ai를 활용해서 쓰는 기능은 LLM 자체 기능은 아니고 Tool을 활용한거임 (LLM + Tool = Agent)

> 참고 사이트 
> * https://bbycroft.net/llm
> * https://poloclub.github.io/transformer-explainer/
> * https://gpt-tokenizer.dev/


* LLM은 다음 토큰을 확률로 예측한다
: 정해진 답을 저장해 두고 꺼내는 것이 아니라, 매 순간 가장 그럴듯한 다음 토큰을 고른다. 

* 토큰과 컨텍스트 윈도우 
** 토큰: 모델이 텍스트를 처리하는 최소 단위  
-> 입력, 출력의 토큰 수에 비례해 시간과 비용이 든다
** 컨텍스트 윈도우: 한번에 입력할 수 있는 토큰 상한선 
-> 넘는 분량은 넣을 수 없으므로, 긴 문서를 통째로 제공하는 데엔 한계 

<img width="894" height="499" alt="image" src="https://github.com/user-attachments/assets/c749599f-5566-4381-a057-521ba28f9a34" />


#### 한계 
* 학습 컷오프
: 학습 시점 이후의 사실, 그리고 학습에 포함되지 않은 사내•비공개 지식은 알지 못한다. 
--> But 요즘 보완, Reasoning Model : 추론 모델 (스스로에게 질문 다시) 
--> '사실'은 아니지만 논리적인 예상을 함 
* 환각 (Halluciation) 
: 모르는 것을 모른다고 하지 않고, 사실처럼 보이는 틀린 내용 생성 
--> But 요즘 보완, GR : LLM 뒤 Input, Output에 가드레일을 설치 
ㄴ 이렇게 LLM 더 잘 활용하고 관리하는 기법 : 'LLM Ops' (+ 프롬프트 엔지니어링, RAG, 파인 튜닝) 

#### Prompt Engineering 
: LLM 개발자가 아닌 사용자로써, LLM 성능을 최대한 잘 할 수 있는 방법은 프롬포트가 유일 
('AI 활용은 Prompt 싸움이다') 


#### LLM Application 구성 요소 
1. 모델 : 텍스트를 생성하는 핵심 엔진
2. 프롬포트 : 입력 설계 - 지시•맥락•예시
3. 도구(tool) : 검색, 계산 등 모델이 직접 못하는 일 
4. 메모리: 이전 대화를 이어가는 상태
5. 검색: 외부 지식을 찾아 입력에 결합

<br><br>

## LangChain 

LLM 앱의 구성요소(프롬포트•모델•파서•도구)를 표준 부품으로 만들어 연결(|)하는 프레임워크 
--> 각 부품이 같은 방식으로 입출력하므로, 자유롭게 갈아끼우고 이어 붙일 수 있다.
<img width="859" height="281" alt="image" src="https://github.com/user-attachments/assets/c7b356e7-029c-46b3-9fff-b0187aba6ee6" />


* 사용 이유 
1. LLM 제공 회사의 고유 SDK에 종속되지 않기 위해
2. LLM App을 더 쉽게 만들기 위해 

+) Lang 시리즈 
** DeepAgent: 사용성 굉장히 편함
** Langchain
** Langraph: 개발성은 불편함, 자유도 높음 
** LangSmith(Agent Ops)

ㄴ 보통 Agent 개발 = Langraph 기반 + Langchain 
ㄴ But 속도에 문제가 있다면, SDK를 쓸 수 밖에 없는 상황이 올 수도 있다. (자유도는 가장 높음) 


* 패키지 구성 (생태계) 
** langchain : 체인, 에이전트 등 조립 가능
** langchain-openai : OpenAI 모델 연결(ChatOpenAI)
** langchain-core : 프롬포트, 파서 등 기본 부품 

<br><br>

## PromptTemplate 
: 자주 쓰는 프롬포트 형식을 활용 ('템플릿화') 
--> 변수 슬롯을 포함하여 입력 수정 

#### ChatPromptTemplate 
= system-human 메세지 + {변수} 슬롯
; 역할(system)은 고정하고, 바뀌는 입력만 {변수}로 비워두어 
 system-human 메세지 구조가 그대로 템플릿이 됨 
* system prompt : 역할•규칙 (고정) ex. LLM에 role 부여, 인풋으로 받으면 안되는 금지어, LLM을 시스템적으로 구동시킬 때 필요한 규칙
> 참고 : https://platform.claude.com/docs/ko/release-notes/system-prompts
=> Agent 만들 때도 매우 중요 
* human(user) prompt: 사용자가 입력하는 프롬포트 


















 
