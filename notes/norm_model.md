# Norm (test-time normalization) 정리

## 목적
- 테스트 시 배치 통계를 이용해 모델을 적응(adaptation)시키는 경량 방법.
- `BatchNorm`의 동작을 테스트 환경에 맞게 바꿔서 온라인/배치 독립적 적응을 구현.

## `collect_stats` 요약
- 역할: 모델 내부의 모든 `nn.BatchNorm2d` 모듈에서 상태 버퍼들을 수집해 `(stats, names)`로 반환.
- 반환값:
  - `stats`: 텐서 리스트 (예: `running_mean`, `running_var`, `num_batches_tracked`)
  - `names`: 각 텐서에 대응하는 이름 문자열(예: `"layer1.bn1.running_mean"`)
- 내부 변수 의미:
  - `nm`: 모듈 이름 (문자열). 최상위면 빈 문자열 `""`.
  - `m`: 모듈 인스턴스
  - `ns`: 모듈의 `state_dict()` 키(문자열), 예: `running_mean`, `running_var`, `num_batches_tracked`.
  - `s`: 해당 키의 값(주로 `torch.Tensor`).

## BatchNorm 상태 버퍼 설명
- `running_mean`, `running_var`: 누적 통계(텐서). 평가(`eval()`) 시 보통 사용.
- `num_batches_tracked`: 정수 텐서. `training`이고 `track_running_stats=True`일 때 순전파마다 1씩 증가.
  - `momentum=None`이면 누적 평균(cumulative moving average)을 계산할 때 사용됨.

## 하이퍼파라미터
- `eps`: 분모 안정화 상수, 정규화에서 `sqrt(var + eps)`를 사용해 수치 불안정 방지.
- `momentum`: 러닝 버퍼 갱신 계수. PyTorch 갱신식(개략):
  $$running \leftarrow (1 - momentum) \times running + momentum \times batch\_stat$$
  - 값이 클수록 최신 배치에 더 민감하게 적응.

## `configure_model`이 하는 일
- 모든 `nn.BatchNorm2d`에 대해 다음을 설정:
  - `m.train()` 호출 → 순전파에서 배치 통계를 사용하도록 함.
  - `m.eps` 및 `m.momentum` 설정.
  - `reset_stats=True`이면 `m.reset_running_stats()` 호출 → `running_*`를 초기화.
  - `no_stats=True`이면 `m.track_running_stats = False` 및 `running_mean/var = None` → 버퍼를 사용하지 않음.

## `Norm`의 적응(Adaptation) 방식
- 기본(온라인 TTA): `track_running_stats=True` (PyTorch 기본)
  - 매 배치에서 배치 통계로 정규화하고 동시에 `running_mean/var`는 `momentum`으로 갱신.
  - 결과: 배치 순서에 따라 누적적으로 적응(online test-time adaptation).
- 배치 독립적(TTBA, batch-independent): `track_running_stats=False`
  - 러닝 버퍼를 유지·갱신하지 않음. 항상 현재 배치 통계만 사용.
  - 장점: 과거 배치 영향 제거. 단점: 작은 배치에서는 통계 불안정 가능.
- `reset_stats=True`는 시작 시 기존 학습 통계를 지우고 새 통계로 누적 적응을 시작할 때 사용.

## 실전 팁 / 점검 명령
- 모델의 BN 설정(각 모듈별)을 확인하려면:
```python
from robustbench.utils import load_model
from conf import cfg, load_cfg_fom_args
import torch
load_cfg_fom_args("check")
model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, None).cuda()
for nm, m in model.named_modules():
    if isinstance(m, torch.nn.BatchNorm2d):
        print(nm, "track_running_stats=", m.track_running_stats, "momentum=", m.momentum,
              "running_mean_is_none=", m.running_mean is None)
```

- 로그 파일 위치:
  - 기본 출력 디렉터리: `./output`
  - 로그 파일명: 실행 시 `--cfg` 파일 basename + 타임스탬프, 예: `norm_YYMMDD_HHMMSS.txt`.
  - 확인 예:
```bash
ls -l ./output
tail -n 200 ./output/norm_*.txt
```

## 결론(핵심)
- 네가 쓴 설명이 정확함: 기본 `track_running_stats=True`이면 `running_*`가 배치별로 갱신되어 온라인 적응이 이뤄짐.
- 배치 독립적(각 배치만으로 정규화, 이전 배치 영향 없음)을 원하면 `track_running_stats=False`로 설정.

---
(원하면 이 파일을 `notes/norm_model.md` 대신 다른 경로로 저장하거나, 영어 버전으로 변환해 드릴게요.)
