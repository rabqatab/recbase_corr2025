# RecBase 통합 PRD (Vibe Coding + Paper-grounded)

Status: v1 (cursor+gpt5 통합, 논문 반영)

## 1. Executive Summary

- 문제: 언어 중심 사전학습과 추천(task) 간 괴리로 인해 LLM 기반 제로샷·크로스도메인 일반화가 제한됨.
- 해법: (1) 통합 아이템 토크나이저(CL‑VAE)로 아이템을 계층적 개념 ID로 정규화, (2) 개념 ID 시퀀스에 대한 자회귀(AR) 사전학습.
- 범위: 데이터 수집/전처리 → 토크나이저 사전학습 → AR 사전학습 → 제로샷 평가 → (옵션) 소량 파인튜닝.
- 기대효과: 8개 미보던 데이터셋에서 LLM(최대 7B) 대비 동급/우수 성능, 효율적 추론(소어휘, 고효율).

## 2. YAGNI 원칙 (You Aren’t Gonna Need It)

- v1에서는 다음을 구현하지 않음(명시적으로 제외):
  - 대규모 웹 크롤링/크로울 파이프라인(공개 데이터셋만 사용)
  - 멀티모달(이미지/오디오) 본격 학습(텍스트 기반 + 어댑터 훅만 준비)
  - 온디바이스 추론 최적화/양자화/프루닝(후속 단계)
  - 분산 학습 오케스트레이션/스케줄러(단일/DP 우선)
  - 온라인 A/B 테스트 인프라(오프라인 평가만)
- 설계 원칙: “지금 필요한 것”만, 논문 실험 재현에 필수인 경로만 우선 구현.

## 3. Goals

- 제로샷/크로스도메인 추천 재현 가능한 프레임워크 제공(uv 기반 실행).
- 통합 스키마/전처리, 토크나이저(CL‑VAE), AR 모델, 평가 파이프라인.
- 재현성: 고정 시드, 로그/체크포인트/설정 저장.

## 4. Architecture

- Data layer: 통합 스키마, 캐시/샤딩, 후보 아이템 풀 구성.
- Feature layer: 텍스트 인코더 → 연속 임베딩 e 생성 → CL‑VAE로 개념 ID 토큰화.
- Model core: 개념 ID 시퀀스용 디코더 전용 Transformer(AR)로 다음 토큰 예측.
- Objectives: 토크나이저 복원/코드북/엔트로피 손실 + AR 크로스엔트로피.
- Evaluation: 제로샷(도메인/아이템 콜드)·소량 파인튜닝(옵션) + HR/NDCG/MRR.

### 4.1 데이터 스키마(통합)

- interactions: `user_id, item_id, timestamp, label(1/0), context{domain, locale,...}`
- items: `item_id, title, categories[], description, text(정형 템플릿), ...`

### 4.2 아이템 텍스트 정형화(Formatted Text Description)

- `text = [CAT1] [CAT2] [CAT3] [CAT4] [SEP] title [SEP] description`
- 도메인별 결측은 생략, 토큰 길이/정규화(소문자, Unicode NFC, 불필요 기호 최소화).

## 5. Methodology (논문 기준)

사용자 시퀀스 `s = (i_1, ..., i_T)`, 각 아이템의 정형 텍스트 `x_i`.

### 5.1 RQ‑VAE 예비(Preliminaries)

연속 임베딩 `e ∈ R^d`를 인코더 `E`로 잠재 `z`로 사상:
$$
z := E(e) \tag{1}
$$
수준별 코드북 `\{C_d\}_{d=1}^m`에서 잔차 `r_d`의 최근접 임베딩 선택:
$$
c_d = \underset{k}{\arg\min}\, \lVert r_d - e_k \rVert,\quad e_k \in C_d \tag{2}
$$
잔차의 계층적 갱신(거칠→세밀):
$$
r_{d+1} := r_d - e_{c_d}. \tag{3}
$$
`m`개 코드워드(개념 ID) 튜플이 `e`를 근사.

### 5.2 CL‑VAE(커리큘럼 학습 도입) 토크나이저

- 인코딩: `\mu, \log\sigma^2 = E(e)`, `z = \mu + \sigma \odot \epsilon`, `\epsilon \sim \mathcal{N}(0,I)`
- 커리큘럼: 총손실 수렴 시 `used_level` 증가(깊은 코드북 점진적 활성화)
- 양자화: `z_q, indices, L_Q = rqvae(z, \{C_d\}_{d=1}^{used\_level})`
- 코드북 재초기화: 사용률 저하 시 `C_0 ← KMeans(z)`
- 손실: 복원 `L_R = \lVert D(z_q) - e \rVert_2^2`, 코드북/커밋 `L_Q`, 사용 엔트로피 `L_e`

토크나이저 총손실:
$$
\mathcal{L}_{tok} = L_R + L_Q + \gamma L_e.
$$

의사코드(Algorithm 1 요약):
```python
def train_cl_vae_step(e, E, D, codebooks, used_level, gamma):
    mu, logvar = E(e)
    z = mu + (0.5 * logvar).exp() * torch.randn_like(mu)
    z_q, indices, L_Q = rqvae(z, codebooks[:used_level])
    if codebook_usage_low(codebooks[0]):
        codebooks[0] = kmeans_init(z)
    L_e = entropy_loss(indices)
    L_R = mse_loss(D(z_q), e)
    return L_R + L_Q + gamma * L_e
```

### 5.3 개념 ID 기반 자회귀(AR) 사전학습

사용자 시퀀스의 아이템 개념 ID를 연결하여 다음 토큰 예측:
$$
\mathcal{L}_{gen}(\theta) = - \sum_{(u,s)} \sum_{t=1}^{T} \sum_{\ell=1}^{m}
\log p_\theta\big(c_{i_t}^{(\ell)}\;\big|\;\text{prefix}(s,t,\ell)\big).
$$
후보 `j`에 대한 점수(제로샷 순위):
$$
s(u, j) = \log p_\theta\big(z_j \mid z_{i_{\le T}}\big),
$$
여기서 `z_j`는 후보 텍스트→토크나이저로 얻은 개념 ID 시퀀스.

의사코드(AR 학습 루프):
```python
def train_ar(model, loader, cfg):
    model.train()
    for batch in loader:  # (hist_ids, target_ids)
        logits = model(batch.hist_ids)
        loss = cross_entropy(logits.view(-1, logits.size(-1)), batch.target_ids.view(-1))
        optimizer_zero_step_backward_step(loss, model, cfg)
```

## 6. Datasets & Benchmarks

- 사전학습: 15개 도메인(약 4.5M 아이템, 35M 인터랙션) 유사 공개셋으로 재현(도메인 어댑터 제공).
- 평가: 8개 미보던 데이터셋(예: Yelp, Steam, H&M, HotelRec, MovieLens, Microlens 등) 제로샷/크로스도메인.
- 공통 절차: `fetch → raw cache → preprocess → unified parquet`.

## 7. Preprocessing

- 텍스트 정규화(소문자, Unicode NFC), 불필요 기호 최소화.
- 사용자 시퀀스: 타임스탬프 정렬, 중복 제거, 길이 L_max 절단.
- 후보 풀: 도메인 홀드아웃/콜드 아이템 샘플링, 인배치/샘플 음성 혼합.

## 8. Evaluation

- 지표: HR@K, NDCG@K, MRR; 추론 지연/메모리.
- 프로토콜:
  - 제로샷(도메인): 특정 도메인 전량 홀드아웃 후 평가.
  - 제로샷(아이템 콜드): 학습 인터랙션에 등장하지 않은 아이템만 테스트.
  - 소량 파인튜닝(옵션): 제로샷 대비 향상치 보고.

## 9. Experiments & Ablations

- 베이스라인: Qwen2(0.5B/1.5B), Mistral-7B, phi-3B, GptRec-7B 등 + SASRec/BERT4Rec.
- CL‑VAE 코드북 아블레이션: 크기≈2048/레벨=4가 효율·성능 균형(충돌율/활용률 분석).
- 구성요소: 정형 텍스트, 코드북 재초기화, 커리큘럼 학습 on/off.

## 10. Reproducibility

- 고정 시드, 결정적 로더, 의존성 버전 로깅.
- 체크포인트/설정/지표(JSONL) 저장.

## 11. CLI & uv 실행

- 환경 구성: `uv sync`  (샌드박스일 때 `export UV_CACHE_DIR=.uv_cache` 권장)
- 명령:
  - `uv run recbase fetch --dataset <name> --out <dir>`
  - `uv run recbase preprocess --dataset <name> --cfg <yaml>`
  - `uv run recbase pretrain --cfg <yaml>`
  - `uv run recbase eval --cfg <yaml> --mode zero-shot`
- 의존성 관리: `uv add torch einops polars pyarrow hydra-core typer rich`  /  Dev: `uv add --dev pytest ruff black`

## 12. 스크립트 ↔ 논문 섹션 매핑(필수 표기 규칙)

- 각 스크립트 파일 상단에 “Paper Section:” 메타 주석으로 매핑을 명시한다.
- 매핑 표(초안):
  - `recbase/cli/main.py` — Paper Section: 전체(개요 Fig.1), 실행 파이프라인
  - `recbase/data/fetch.py` — Section 2(데이터 수집 개요), 실험 섹션의 데이터셋
  - `recbase/data/preprocess.py` — Section 3.2(통합 특성 표현 공간), 정형 텍스트
  - `recbase/tokenizer/cl_vae.py` — Section 3.1(Preliminary), Algorithm 1(CL‑VAE), Fig.1(a),(b)
  - `recbase/tokenizer/rq_vae_ops.py` — Section 3.1 식 (1)–(3)
  - `recbase/models/ar_transformer.py` — Section 3.3(자회귀 사전학습), Fig.1(c)
  - `recbase/train/train_tokenizer.py` — Section 3.2 + Algorithm 1(훈련 절차)
  - `recbase/train/train_ar.py` — Section 3.3(AR 목적식)
  - `recbase/eval/zero_shot.py` — 평가 섹션(제로샷 도메인/콜드 아이템)
  - `recbase/utils/metrics.py` — 평가 지표 정의(HR/NDCG/MRR)
  - `configs/*.yaml` — 실험 설정(데이터/토크나이저/AR/평가)

주석 예시:
```python
# Paper Section: 3.2 Unified Feature Representation Space (Formatted Text)
```

## 13. Implementation Plan (YAGNI 기반)

1) v1 스캐폴딩: 패키지/CLI/설정/메트릭스(최소 경로)  
2) 전처리 구현: 정형 텍스트·시퀀스 구성·파케이 저장  
3) CL‑VAE 최소 구현: 코드북 2K, 레벨 4, 손실/커리큘럼  
4) AR 모델: 디코더 전용 Transformer, CE 학습  
5) 제로샷 평가: 도메인 홀드아웃/콜드 아이템, HR/NDCG/MRR  
6) 아블레이션: 코드북 크기/레벨, 구성요소 on/off  

## 14. Timeline & Milestones

- M1(주차1): 스키마/전처리/CLI 스캐폴딩 완료
- M2(주차2): CL‑VAE 토크나이저 최소 학습/토큰화 파이프라인
- M3(주차3): AR 사전학습 + 제로샷 평가 루프
- M4(주차4): 아블레이션/리포트/문서화

## 15. Risks & Mitigations

- 데이터 접근성/라이선스: 공개 대체셋 어댑터 제공, 링크/해시 고정
- 코드북 붕괴/활용률 저하: 커리큘럼, KMeans 재초기화, 사용 엔트로피 가중치 조절
- 추론 지연: 소어휘 유지, 배치화, 캐시/샤딩

## 16. Success Criteria

- 제로샷 지표: 주요 벤치마크에서 베이스라인 대비 동급/우수
- 재현성: 동일 설정에서 ±1%p 내 결과 재현
- 효율성: 추론 레이턴시/메모리 보고 및 개선 근거 확보

