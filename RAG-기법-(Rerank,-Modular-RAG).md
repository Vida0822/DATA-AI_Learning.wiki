## RAG 
* LLM의 한계 
: 사내 문서를 알지 못함 <br>
-> 필요한 지식을 프롬포트에 입력해서 넣어줘야 함 <br> 
=> RAG : Retrieve(검색), Augment(증강), Generation(생성) <br>
ㄴ 그 중, Retrieval 가 가장 중요 <br>
: Q와 D에 대해 필요한 문서만 쏙쏙 찾아서 필요한 지식을 선별하는 것이 중요 

* RAG의 진화 
1. Native RAG : 검색->생성
2. Advanced : 품질 기법
3. Modular: 재구성
4. Agentic: 스스로 판단 


> 'Modular RAG' 
: 기술이 따로 있는게 아니라, 모듈 형식의 디자인 패턴을 의미 
1) 3요소인 Retrieve(검색), Augment(증강), Generation(생성)을 
2) 모듈 형태로 다 쪼개서
3) LLM based Application 적용 할 때, 
4) 선형 (R->A->G)이 아닌 분기•반복 가능한 유연한 그래프 형태로 만드는 것 (자유롭게 재구성) 
5) 필요 시 분기, 반복, 라우팅, 융합, 메모리, 재정렬 모듈도 추가 

=> 이 전체 형태 자체를 '모듈러 하다~'

* 필요 기술 
1. RAG
2. LangGraph 
3. LangChain (Langgraph 는 파이프라인, 흐름을 구현해주는 거고, 각각의 기능은 결국 LangChain으로 구현해야함)

<img width="519" height="599" alt="image" src="https://github.com/user-attachments/assets/74e2d3f3-7bd7-4215-a05f-c709e68e458f" />


