# system.py
이미지로부터 3D scene 표현을 생성, 이를 다양한 방식으로 렌더링 or 3D메시로 추출<br/>
이미지 -> scene code -> 렌더링 이미지 or 3D메시


### scene code란?
- 3차원 장면(scene)의 정보를 압축적으로 인코딩한 벡터 표현
- forward method에서 이미지를 입력받아 scene code를 생성
- 이 scene code를 decoder 및 renderer에 입력해 다양한 시점에서의 렌더링된 이미지를 얻을 수 있고, 3D mesh로 변환 가능

### 3D mesh란?
- 3차원 물체의 기하구조를 정의하는 데이터 구조
- vertex의 3차원 좌표와 면의 정보로 이루어져 있음
- 밑의 extract method에서 scene code를 입력받아 Marching Cubes알고리즘을 사용해 3D mesh 생성
- 생성된 3D mesh는 trimesh라이브러이의 Trimesh객체로 반환


## forward method<br/>
```
def forward(
        self,
        image: Union[
            PIL.Image.Image,
            np.ndarray,
            torch.FloatTensor,
            List[PIL.Image.Image],
            List[np.ndarray],
            List[torch.FloatTensor],
        ],
        device: str,
    ) -> torch.FloatTensor:
        rgb_cond = self.image_processor(image, self.cfg.cond_image_size)[:, None].to(device)
        batch_size = rgb_cond.shape[0]

        input_image_tokens: torch.Tensor = self.image_tokenizer(
            rearrange(rgb_cond, "B Nv H W C -> B Nv C H W", Nv=1),
        )

        input_image_tokens = rearrange(input_image_tokens, "B Nv C Nt -> B (Nv Nt) C", Nv=1)

        tokens: torch.Tensor = self.tokenizer(batch_size)

        tokens = self.backbone(
            tokens,
            encoder_hidden_states=input_image_tokens,
        )

        scene_codes = self.post_processor(self.tokenizer.detokenize(tokens))
        return scene_codes
``` 
forward method는 모델의 추론 로직으로
1. 입력 이미지를 전처리하여 rgb_cond 텐서로 변환
2. image_tokenizer를 통해 이미지 특징을 토큰으로 인코딩
3. self.backbone을 통해 이미지 토큰 + 초기 토큰 = 최종 토큰 시퀀스를 얻음
4. post_processor를 사용해 토큰 시퀀스를 scene code로 디코딩
5. scene code 를 반환
<br/>

## render method
```
def render(
        self,
        scene_codes,
        n_views: int,
        elevation_deg: float = 0.0,
        camera_distance: float = 1.9,
        fovy_deg: float = 40.0,
        height: int = 256,
        width: int = 256,
        return_type: str = "pil",
    ):
        rays_o, rays_d = get_spherical_cameras(
            n_views, elevation_deg, camera_distance, fovy_deg, height, width
        )
        rays_o, rays_d = rays_o.to(scene_codes.device), rays_d.to(scene_codes.device)

        def process_output(image: torch.FloatTensor):
            if return_type == "pt":
                return image
            elif return_type == "np":
                return image.detach().cpu().numpy()
            elif return_type == "pil":
                return Image.fromarray(
                    (image.detach().cpu().numpy() * 255.0).astype(np.uint8)
                )
            else:
                raise NotImplementedError

        images = []
        for scene_code in scene_codes:
            images_ = []
            for i in range(n_views):
                with torch.no_grad():
                    image = self.renderer(
                        self.decoder, scene_code, rays_o[i], rays_d[i]
                    )
                images_.append(process_output(image))
            images.append(images_)

        return images
```
입력된 scene code를 여러 시점에서 렌더링하는 역할
1. get_spherical_cameras 함수를 통해 다양한 시점의 광선 원점, 방향을 계산
2. process_output 함수는 반환할 이미지 형식 설정(PyTorch 텐서, NumPy 배열 또는 PIL 이미지)
3. 각 scene code에 대해 다양한 시점의 이미지를 렌더링. renderer, decoder를 사용해 광선 정보로 부터 이미지를 생성
4. 렌더링 이미지 목록을 반환
<br/>

## set_marching_cubes_resolution
```
def set_marching_cubes_resolution(self, resolution: int):
        if (
            self.isosurface_helper is not None
            and self.isosurface_helper.resolution == resolution
        ):
            return
        self.isosurface_helper = MarchingCubeHelper(resolution)
```
Marching Cubes 알고리즘에서 사용되는 해상도를 설정하는 역할
<br/>

## extract_mesh
```
def extract_mesh(self, scene_codes, resolution: int = 256, threshold: float = 25.0):
        self.set_marching_cubes_resolution(resolution)
        meshes = []
        for scene_code in scene_codes:
            with torch.no_grad():
                density = self.renderer.query_triplane(
                    self.decoder,
                    scale_tensor(
                        self.isosurface_helper.grid_vertices.to(scene_codes.device),
                        self.isosurface_helper.points_range,
                        (-self.renderer.cfg.radius, self.renderer.cfg.radius),
                    ),
                    scene_code,
                )["density_act"]
            v_pos, t_pos_idx = self.isosurface_helper(-(density - threshold))
            v_pos = scale_tensor(
                v_pos,
                self.isosurface_helper.points_range,
                (-self.renderer.cfg.radius, self.renderer.cfg.radius),
            )
            with torch.no_grad():
                color = self.renderer.query_triplane(
                    self.decoder,
                    v_pos,
                    scene_code,
                )["color"]
            mesh = trimesh.Trimesh(
                vertices=v_pos.cpu().numpy(),
                faces=t_pos_idx.cpu().numpy(),
                vertex_colors=color.cpu().numpy(),
            )
            meshes.append(mesh)
        return meshes
```
scene code로 부터 3D mesh를 추출
1. 위의 set_marching_cubes_resolution를 호출해 해상도 설정
2. 각 scene code에 
  - renderer.query_triplane을 사용해 grid vertices(격자 버텍스)에서의 밀도 값을 계산
  - 밀도 값을 이용해 vertices 위치와 삼각형 index 추출
  - vertices위의 색상 값 계산
  - 위의 세가지(vertices 위치, 삼각형 index, vertices색상)를 이용해 mesh 생성
<br/>

## 정리
이미지를 입력으로 받아 encoder를 통해 3차원 장면 정보를 압축된 벡터 형태인 scene code로 encoding합니다.

이렇게 생성된 scene code를 decoder와 renderer에 입력하여 decoding 과정을 거쳐 다음 두 가지 출력

 1. 렌더링된 이미지: 다양한 시점에서의 렌더링 이미지를 생성
 2. 3D 메시: Marching Cubes 알고리즘을 사용하여 scene code로부터 3차원 메시를 추출

즉, 이 모델은 이미지를 입력받아 scene code라는 압축된 3차원 표현을 생성하고, 이를 디코딩하여 렌더링 이미지나 3D 메시와 같은 다양한 출력물을 생성할 수 있음.
