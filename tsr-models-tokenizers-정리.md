# tokenizers
## `image.py`
**DINOSingleImageTokenizer**라는 클래스를 정의
이 클래스는 이미지를 DINO (Distilled and Noisy) 모델에 입력으로 사용할 수 있는 형태로 변환하는 역할

### 모듈 정리

> `from dataclasses import dataclass` : 파이썬의 데이터 클래스를 사용하기 위한 모듈 호출 <br>
> `import torch, import torch.nn as nn` : PyTorch 라이브러리. <br>
> `from einops import rearrange` : Einops라는 라이브러리에서 rearrange 함수 호출. 이 함수는 텐서의 차원을 재배열하는데 사용 <br>
> `from huggingface_hub import hf_hub_download` : Hugging Face의 모델 허브에서 모델을 다운로드하는 함수 호출 <br>
> `from transformers.models.vit.modeling_vit import ViTModel` : Hugging Face의 transformers 라이브러리에서 Vision Transformer 모델 호출 <br>
> `from ...utils import BaseModule` : 상위 디렉토리의 utils 모듈에서 BaseModule을 호출 <br>

### DINOSingleImageTokenizer
BaseModule을 상속받아 구현. 
configure 메서드를 통해 모델을 설정하고, forward 메서드를 통해 이미지를 처리

> BaseModule
> tsr/utils.py 파일에 정의된 기본 클래스
> PyTorch의 nn.Module을 상속받아 사용하며, 모든 모듈이 공통적으로 필요한 메서드와 설정을 정의
>> `Config` : 모든 하위 클래스에서 사용할 수 있는 기본 설정 클래스 <br>
>> `cfg` : `Config` 클래스의 인스턴스로, 각 모듈의 설정을 저장 <br>
>> `__init__` : 클래스를 초기화하는 메서드. 이 메서드에서는 `cfg`를 설정하고 `configure`메서드를 호출 <br>
>> `configure` : 모듈의 구성을 설정하는 메서드. 이 메서드는 NotImplementedError를 발생시키므로, 각 하위 클래스에서 이 메서드를 오버라이드하여 구현해야 함 <br>

#### `configure()` 메서드
- Hugging Face의 모델 허브에서 사전 훈련된 모델을 다운로드하고, 이를 `ViTModel`로 로드
- enable_gradient_checkpointing 설정이 활성화되어 있으면, 모델의 gradient checkpointing을 활성화. 이는 메모리 사용량을 줄이기 위한 기법.
- 이미지의 평균과 표준편차를 버퍼에 등록. 이 값들은 이미지를 정규화하는 데 사용.

```python
self.register_buffer(
            "image_mean",
            torch.as_tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
```

> `as_tensor()` : Python의 리스트나 numpy 배열 등을 PyTorch의 텐서로 변환하는데 사용 <br>
> [ <br>
>  [ <br>
>   [ <br>
>    [[0.485], <br>
>     [0.456], <br>
>     [0.406]] <br>
>   ] <br>
>  ] <br>
> ]

#### `forward()` 메서드
forward() 메서드는 모델의 순전파를 수행하는 함수. 이 메서드는 이미지를 입력으로 받아, 해당 이미지를 모델을 통해 처리하고 결과를 반환

1. input image의 차원이 4인 경우 `packed`를 True로 설정하고 이미지에 차원을 추가. 단일 이미지인지 배치(batch)인지 확인

> `images.unsqeeze(1)` : images 텐서의 두 번째 차원에 새로운 차원을 추가

2. `batch_size, n_input_views = images.shape[:2]` : 이미지의 배치 크기와 입력 뷰의 수를 가져옴
3. 정규화. 각 픽셀 값을 평균으로 빼고 표준 편차로 나눔. 정규 분포를 따르게 함

```python
self.register_buffer(
            "image_mean",
            torch.as_tensor([0.485, 0.456, 0.406]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
self.register_buffer(
            "image_std",
            torch.as_tensor([0.229, 0.224, 0.225]).reshape(1, 1, 3, 1, 1),
            persistent=False,
        )
```

> ImageNet 데이터셋의 RGB 채널별 평균과 표준편차를 미리 계산한거

4. 정규화된 이미지를 모델에 전달하고 출력을 `out`으로 저장. `rearrange()` 함수를 사용하여 차원 재배열

```python
out = self.model(
            rearrange(images, "B N C H W -> (B N) C H W"), interpolate_pos_encoding=True
        )
local_features = rearrange(
            local_features, "(B N) Ct Nt -> B N Ct Nt", B=batch_size
        )
```

> "B N C H W -> (B N) C H W"는 5차원 텐서를 받아 첫 번째와 두 번째 차원을 합친 4차원 텐서로 변환. B는 배치 크기, N은 입력 뷰의 수, C는 채널 수, H는 높이, W는 너비<br>
> "(B N) Ct Nt -> B N Ct Nt"는 4차원 텐서를 받아 첫 번째와 두 번째 차원을 분리한 5차원 텐서로 변환. 여기서 Ct는 채널 수, Nt는 토큰 수

5. `local_features, global_features = out.last_hidden_state, out.pooler_output` : 특징 추출
6. `local_features` 의 차원을 재배열. 배치 크기 x 입력 뷰의 수 x 채널 수 x 토큰 수 형태로 만듦

```python
local_features = local_features.permute(0, 2, 1)
```

> `permute()` : PyTorch에서 제공하는 메서드 <br>
> 텐서의 차원을 재배열하는데 사용. 이 메서드는 인자로 받은 차원의 순서에 따라 텐서의 차원을 재배열

7. 만약 입력 이미지가 단일 이미지였다면, `local_features`의 차원을 줄임
8. `local_features`을 반환

이 메서드는 이미지를 모델에 전달하고, 모델의 출력을 처리하여 필요한 형태로 반환하는 역할.
이를 통해 이미지에 대한 모델의 예측을 확보.

- `images` : 5차원 텐서.
Image : (Batch size, Input views, Channels, Height, Width)

<dl>
    <dt>배치 크기(Batch size)</dt>
    <dd>한 번에 처리하는 이미지의 수</dd>
    <dt>입력 뷰의 수(Input views)</dt>
    <dd>각 이미지에 대한 뷰(즉, 변형 또는 증강)의 수</dd>
    <dt>채널 수(Channels)</dt>
    <dd>이미지의 채널 수. 일반적으로 RGB 이미지의 경우 이 값은 3</dd>
    <dt>높이(Height)</dt>
    <dd>이미지의 높이</dd>
    <dt>너비(Width)</dt>
    <dd>이미지의 너비</dd>
</dl>

4차원 이미지도 가능. 이 경우, 이미지는 단일 뷰를 가진 배치로 간주
`packed`변수는 True로 설정, 이미지에 차원이 추가
Image : (Batch size, 1, Channels, Height, Width)

---

## `triplane.py`
`Config`라는 데이터 클래스를 내부에 정의하고 있으며, `plane_size`와 `num_channels`라는 두 가지 필드를 가지고 있다. 이 필드들은 `Triplane1DTokenizer()` 클래스의 설정을 나타내며, `self.cfg` 를 통해 접근할 수 있음.

### `configure()`
`self.embeddings`라는 이름의 파라미터를 초기화. 

```python
self.embeddings = nn.Parameter(
            torch.randn(
                (3, self.cfg.num_channels, self.cfg.plane_size, self.cfg.plane_size),
                dtype=torch.float32,
            )
            * 1
            / math.sqrt(self.cfg.num_channels)
        )
```

> 이 파라미터는 4차원 텐서로, 크기는 (3, self.cfg.num_channels, self.cfg.plane_size, self.cfg.plane_size) <br>
> 이 텐서의 값은 표준 정규 분포에서 무작위로 선택한 후, self.cfg.num_channels의 제곱근으로 나누어줌 <br>
> `randn()` : 주어진 형태의 텐서를 생성하고 그 안에 표준 정규 분포(평균 0, 표준편차 1)에서 무작위 값을 채워 넣음
>> `torch.randn(*size, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)` <br>
>> `*size` : 생성할 텐서의 형태를 나타내는 0개 이상의 정수. 예를 들어, torch.randn(3, 4)는 3x4 행렬을 생성 <br>
>> `out` : 선택적 인수로, 결과를 저장할 텐서를 지정 <br>
>> `dtype` : 결과 텐서의 데이터 타입을 지정 <br>
>> `layout` : 텐서의 메모리 레이아웃을 지정 <br>
>> `device` : 텐서를 생성할 장치를 지정. 예를 들어, torch.device('cuda:0')는 첫 번째 CUDA 장치에서 텐서를 생성 <br>
>> `requires_grad` : 텐서에 대해 자동 미분을 사용할지 여부를 지정

### `forward()`
PyTorch의 nn.Module 클래스에서 오버라이드하는 메서드 <br>
입력으로 `batch_size`를 받아, `self.embeddings` 텐서를 `batch_size`만큼 복제한 후, 텐서의 형태를 변경하여 반환. <br>
여기서는 einops 라이브러리의 repeat와 rearrange 함수를 사용하여 텐서의 복제와 형태 변경을 수행

### `detokenize()`
입력으로 `tokens` 라는 텐서를 받아, 이 텐서의 형태를 변경하여 반환. <br>
먼저, `tokens` 텐서의 크기가 올바른지 확인하기 위해 assert 문을 사용 <br>
그 후, einops 라이브러리의 rearrange 함수를 사용하여 텐서의 형태를 변경

```python
def detokenize(self, tokens: torch.Tensor) -> torch.Tensor:
    batch_size, Ct, Nt = tokens.shape
    assert Nt == self.cfg.plane_size**2 * 3
    assert Ct == self.cfg.num_channels
    return rearrange(
        tokens,
        "B Ct (Np Hp Wp) -> B Np Ct Hp Wp",
        Np=3,
        Hp=self.cfg.plane_size,
        Wp=self.cfg.plane_size,
    )
```

> `(batch_size, num_channels, plane_size**2 * 3)` 형태 <br>
> `plane_size` : 각 플레인의 높이와 너비 <br>
> `num_channels` : 채널 수