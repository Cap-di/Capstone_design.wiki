## 설치 
`pip install transformers`

## Pipeline
인스턴스된 모델 호출
```
from transformers import pipeline

# 음성인식 모델 인스턴스
generator = pipeline(task="automatic-speech-recognition")
# 인스턴스된 모델에 음성 데이터 input
generator("https://huggingface.co/datasets/Narsil/asr_dummy/resolve/main/mlk.flac")
# 결과
# ->{'text': 'I HAVE A DREAM BUT ONE DAY THIS NATION WILL RISE UP LIVE UP THE TRUE MEANING OF ITS TREES'}
```
### 배치 사이즈
배치 사이즈 조정을 통해 데이터를 한번에 여러개씩 처리할 수 있음
```
generator(model="openai/whisper-large", device=0, batch_size=2)
audio_filenames = [f"audio_{i}.flac" for i in range(10)]
texts = generator(audio_filenames)
```
## AutoClass