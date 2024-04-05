# 모델 학습에 관련된 라이브러리 정리

1. [Adapter](https://arxiv.org/abs/2311.11077) : 파인튜닝(fine-tuning)을 위한 라이브러리. 
***

설치

`pip install adapters`

모델 불러오기 
1. 기반이 될 transformer 모델을 AutoAdapterModel에서 가져온다.
2. model에 adapter를 추가로 로드한다. (기존 모델에 새로운 adapter 결합)
3. 로드한 adapter 활성화

`from adapters import AutoAdapterModel`

`model = AutoAdapterModel.from_pretrained("FacebookAI/roberta-base")`

`adapter_name = model.load_adapter("AdapterHub/roberta-base-pf-imdb")`

`model.active_adapters = adapter_name`

`or model.train_adapter(adapter_name)`


여러 adapter 로드 :
`adapter_names = model.load_adapters(["AdapterHub/roberta-base-pf-imdb", "AdapterHub/roberta-base-ag-news"])`

어텐션 adapter 로드 :
`adapter_name = model.load_attention_adapter("AdapterHub/roberta-base-pf-imdb")`

병렬 adapter 로드 :
`adapter_names = model.load_parallel_adapters(["AdapterHub/roberta-base-pf-imdb", "AdapterHub/roberta-base-ag-news"])`
