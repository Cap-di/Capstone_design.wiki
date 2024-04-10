# isosurface.py
isosurface.py는 3D 볼륨에서 등위면을 계산을 도와주는 Class모음
IsosurfaceHelper와 MarchingCubeHelper 클래스로 구성되어 있음

## isosurface란
한국어로 등위면이라고 하며, 3D 객체에서 같은 평면에 위치한 면이라고 한다.


## IsosurfaceHelper
 IsosurfaceHelper는 3D 그리드에 찍을 좌표값의 범위와 자료형을 정의하는 역할을 한다.
```
class IsosurfaceHelper(nn.Module):
    points_range: Tuple[float, float] = (0, 1)

    @property
    def grid_vertices(self) -> torch.FloatTensor:
        raise NotImplementedError
```
## MarchingCubeHelper
 MarchingCubeHelper는 IsosurfaceHelper를 상속받아 3D 그리드에서의 vertice 생성하고 _grid_vertices에 저장

```
    def __init__(self, resolution: int) -> None:
        super().__init__()
        self.resolution = resolution
        self.mc_func: Callable = marching_cubes
        self._grid_vertices: Optional[torch.FloatTensor] = None
```
해상도를 조절할 수 있음 marching_cubes함수 이용

```
@property
    def grid_vertices(self) -> torch.FloatTensor:
        if self._grid_vertices is None:
            # keep the vertices on CPU so that we can support very large resolution
            x, y, z = (
                torch.linspace(*self.points_range, self.resolution),
                torch.linspace(*self.points_range, self.resolution),
                torch.linspace(*self.points_range, self.resolution),
            )
            x, y, z = torch.meshgrid(x, y, z, indexing="ij")
            verts = torch.cat(
                [x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], dim=-1
            ).reshape(-1, 3)
            self._grid_vertices = verts
        return self._grid_vertices
```
3D 그리드에 정점값들을 원하는 형태로 초기화시켜주는 속성함수로 값이 초기화 되지 않았을 때만 실행됨.

```
    def forward(
        self,
        level: torch.FloatTensor,
    ) -> Tuple[torch.FloatTensor, torch.LongTensor]:
        level = -level.view(self.resolution, self.resolution, self.resolution)
        try:
            v_pos, t_pos_idx = self.mc_func(level.detach(), 0.0)
        except AttributeError:
            print("torchmcubes was not compiled with CUDA support, use CPU version instead.")
            v_pos, t_pos_idx = self.mc_func(level.detach().cpu(), 0.0)
        v_pos = v_pos[..., [2, 1, 0]]
        v_pos = v_pos / (self.resolution - 1.0)
        return v_pos.to(level.device), t_pos_idx.to(level.device)
```
marching cube를 통해 등위면의 삼각형 정점 값을 알아내고 정규화하여 출력한다.

# 결론
이 클래스를 통해 (정확히는 Marching Cube 메소드를 통해) 특징을 가진 등위면을 정규화하여 뽑아내는 메소드를 사용할 수 있다.