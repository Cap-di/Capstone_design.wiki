# utils.py




## `def parse_structured`
- 필드(모델의 매개변수나 하이퍼파라미터)와 구성 파일(configuration file)을 병합하는 역할

- 병합 결과는 scfg에 저장되며, 이는 fields와 cfg의 값이 병합된 OmegaConf 객체이다.
이렇게 병합된 구성은 모델 매개변수와 하이퍼파라미터를 손쉽게 관리할 수 있게 해줌. 코드에서 직접 값을 지정하는 대신, 구성 파일에서 값을 로드하고 필요에 따라 수정할 수 있다. 또한 다양한 실험 설정에 대해 쉽게 구성을 변경할 수 있다.




## `def find_class`
문자열로 표현된 클래스에서, 클래스 자체만 반환
> ex) color.red.size 이라면, color라는 원본(?)클래스가 반환됨





## `def get_intrinsic_from_fov`
시야각(FoV)과 이미지 크기로부터 카메라 내부 매개변수 행렬을 계산




## `class BaseModule(nn.Module)`
모델을 구성할 때 불러서 사용



## `class ImagePreprocessor`
이미지 전처리하고 크기 조정





## `def convert_and_resize`
이미지를 텐서로 변환하고 크기를 조정하여 출력

>input: 이미지데이터 resize할 크기 <br>
>output: resize한 이미지




## `def rays_intersect_bbox`
주어진 광선과 바운딩 박스의 교차점을 계산하고, 출력





## `def chunk_batch`
대규모 입력데이터를 작은 청크로 나누어 지정된 함수를 반복 실행(메모리 부족 문제를 완화하기 위해 사용)
> input: # 실행할 함수, 청크의 크기, 실행할 함수의 인수들 <br>
> output: 실행결과를 반환 <br>




## `def scale_tensor`
텐서의 값 범위를 입력 스케일로 스케일링하고, 그 값을 목표 스케일로 다시 변환




## `def get_activation`
활성화 함수 이름에 따라 해당 활성화 함수를 반환




## `def get_ray_directions`
카메라 좌표계에서 모든 픽셀에 대한 광선 방향을 계산



## `def get_rays`
카메라 좌표계에서의 광선 방향(directions)을 세계 좌표계로 변환
> output: 세계 좌표계의 축을 따라 이동하는 광선의 출발점을 반환



## `def get_spherical_cameras`
구체 좌표계에서 여러 카메라 위치와 광선을 계산
> 주어진 수의 뷰(n_views), 고도(elevation_deg), 카메라 거리(camera_distance), 시야(fovy_deg), 이미지의 높이(height), 너비(width)를 받아 각 카메라의 위치와 광선을 계산




## `def remove_background`
이미지에서 배경을 제거하여 반환




## `def resize_foreground`
이미지의 중요 객체 부분을 주어진 비율로 크기를 조정




## `def save_video`
프레임 이미지 리스트를 비디오 파일로 저장



## `def to_gradio_3d_orientation`
3D mesh를 Gradio 애플리케이션에서 렌더링할 수 있도록 변환