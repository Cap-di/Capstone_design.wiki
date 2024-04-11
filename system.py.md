# system.py의 역할
이미지로부터 3D scene 표현을 생성, 이를 다양한 방식으로 렌더링 or 3D메시로 추출<br/>
이미지 -> scene code -> 렌더링 이미지 or 3D메시

## forward method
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