# 모델 학습에 관련된 라이브러리 정리

1. [Adapter](https://docs.adapterhub.ml/index.html) : 파인튜닝(fine-tuning)을 위한 API. 
2. Transfomer : 사전학습된 모델 다운로드하고 훈련시키는 API.
***

## TripoSR run.py 분석

`chunk_size` : model.renderer.set_chunk_size()로 chunk_size 조절 가능함.
defualt = 8192, 사이즈 늘리면 시간 빨라지고 VRAM 사용 증가.
청크 사이즈가 뭔지는 모르겠음.

`foreground-ratio` : foreground size 와 image 사이즈 비율. default = 0.85

`img` : input image의 path

input 처리 과정

```python
images = []

for i, image_path in enumerate(args.image):
    rembg_session = rembg.new_session()
    image = np.array(Image.open(image_path).convert("RGB"))
    image = remove_background(Image.open(image_path), rembg_session)
    image = resize_foreground(image, args.foreground_ratio)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[:, :, :3] * image[:, :, 3:4] + (1 - image[:, :, 3:4]) * 0.5
    image = Image.fromarray((image * 255.0).astype(np.uint8))
    images.append(image)
```

`i` : 전처리 끝난 이미지 경로에 저장할때 아래 코드 넣으면 됨
```python
if not os.path.exists(os.path.join(output_dir, str(i))):
            os.makedirs(os.path.join(output_dir, str(i)))
        image.save(os.path.join(output_dir, str(i), f"input.png"))
```

추론 과정

```python
for i, image in enumerate(images):
    with torch.no_grad():
        scene_codes = model([image], device=device) # scene_codes 뽑고

    # image랑 mp4 뽑는 과정
    if args.render:
        render_images = model.render(scene_codes, n_views=30, return_type="pil") # scene_codes 넣으면 이미지 나옴
        for ri, render_image in enumerate(render_images[0]):
            render_image.save(os.path.join(output_dir, str(i), f"render_{ri:03d}.png"))
        save_video(
            render_images[0], os.path.join(output_dir, str(i), f"render.mp4"), fps=30
        )

    # 3d mesh 뽑는 과정
    meshes = model.extract_mesh(scene_codes, resolution=args.mc_resolution)
    meshes[0].export(os.path.join(output_dir, str(i), f"mesh.{args.model_save_format}"))
```

## input output 정리

- input
이미지의 path들을 넣으면 되는데 학습 시 전처리 과정은 위쪽 코드 따라하면 될듯

- output

1. 랜더링 이미지와 동영상 중 동영상은 필요 없음.
즉, model에 전처리 끝낸 이미지 리스트(Image.fromarray())를 하나씩 넣어서 `scene_codes` 뽑고
`model.render()`에 `scene_codes` 넣으면 렌더링 이미지 나옴. 이걸로 학습

2. 3D 파일(mesh)
`scene_codes`까지는 똑같이 뽑고
`model.extract_mesh()`에 `scene_codes` 넣으면 3D 파일 나옴. 이걸로 학습


