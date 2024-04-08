### 허연후



거대한 모델을 통째로 tuning 하는 것은 비효율적이다. . . 효율적인 fine-tuning 방법 => **Adapter** 


**Adapter** 
- 원래의 파라미터를 수정하지 않고 특정 작업을 위해 사전 학습된 모델에 추가
- 간단하게 말하자면, 모델 사이에 새로운 layer를 끼워 넣는 방법


- 보통 feed-forward layer 다음에 Adapter layer 추가
- 원래 모델은 freeze 시킨 후, Adapter만 학습시키는 방식
- 훈련할 파라미터가 훨씬 적어져 효율적이라는 장점


> 일반적인 파인 튜닝: 사전 학습된 가중치(A)자체를 업데이트.
> Adaptive 파인 튜닝: 사전 학습된 가중치(A)를 freeze(즉, 냅두고), B라는 새로운 가중치를 더함
 
