LLM 을 갖고 뭔갈 만들건데 (ex. RAG, AGent), 그걸 만드는 수단 
(다른 수단도 있음 ex. Langraph) 

> 부품(prompt, Model Parser) -> LCEL 체인 (파이프로 연결) -> 메모리 (대화 기억) -> 도구 (외부 기능) -> 에이전트 (스스로 도구 선택) 

## LLM (Large Language Model) 
LLM : 언어 생성 - open ai (vs 언어 이해: google)  
ㄴ 우리가 통상 ai를 활용해서 쓰는 기능은 LLM 자체 기능은 아니고 Tool을 활용한거임 (LLM + Tool = Agent)

> 참고 사이트 
> * https://bbycroft.net/llm
> * https://poloclub.github.io/transformer-explainer/

* LLM은 다음 토큰을 확률로 예측한다
: 정해진 답을 저장해 두고 꺼내는 것이 아니라, 매 순간 가장 그럴듯한 다음 토큰을 고른다. 

* 토큰과 컨텍스트 윈도우 
** 토큰: 모델이 텍스트를 처리하는 최소 단위  
-> 입력, 출력의 토큰 수에 비례해 시간과 비용이 든다
** 컨텍스트 윈도우: 한번에 입력할 수 있는 토큰 상한선 
-> 넘는 분량은 넣을 수 없으므로, 긴 문서를 통째로 제공하는 데엔 한계 

<img width="894" height="499" alt="image" src="https://github.com/user-attachments/assets/c749599f-5566-4381-a057-521ba28f9a34" />












 
