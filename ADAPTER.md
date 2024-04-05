## 설치
`pip install adapters`
***
## 모델 불러오기 
1. 기반이 될 transformer 모델을 AutoAdapterModel에서 가져온다.
2. model에 adapter를 추가로 로드한다. (기존 모델에 새로운 adapter 결합)
3. 로드한 adapter 활성화

```
from adapters import AutoAdapterModel

model = AutoAdapterModel.from_pretrained("FacebookAI/roberta-base")
adapter_name = model.load_adapter("AdapterHub/roberta-base-pf-imdb")
model.active_adapters = adapter_name
or model.train_adapter(adapter_name)
```
***
## 다양한 load method
```
여러 adapter 로드 :
adapter_names = model.load_adapters(["AdapterHub/roberta-base-pf-imdb", "AdapterHub/roberta-base-ag-news"])

어텐션 adapter 로드 :
adapter_name = model.load_attention_adapter("AdapterHub/roberta-base-pf-imdb")

병렬 adapter 로드 :
adapter_names = model.load_parallel_adapters(["AdapterHub/roberta-base-pf-imdb", "AdapterHub/roberta-base-ag-news"])
```
***
## Trainer Class
AdapterTrainer 클래스를 통해 각종 파라미터를 조종하여 Adapter를 훈련시킬 수 있다.
```
model.add_adapter(task_name)
model.train_adapter(task_name)

trainings_args =  TrainingsArguments(
    learning_rate=1e-4,
    num_train_epochs=6,
)

trainer = AdapterTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
```
