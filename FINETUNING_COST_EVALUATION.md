# GLM-OCR 파인튜닝 비용 및 타당성 평가

> 시니어 ML 엔지니어 관점에서의 기술 검토 리포트

## 1. 결론 요약

**소량 데이터로 파인튜닝할 만한가? YES, 충분히 해볼 만하다.**

이유:
- 학습 코드를 직접 구현할 필요가 없다 (LLaMA-Factory 통합이 이미 되어 있음)
- 0.9B 모델은 소비자 GPU 1장으로 학습 가능한 크기
- LoRA 기준 8GB VRAM이면 충분 (RTX 3060~4060 급)
- 예제 데이터셋 자체가 10장짜리 소량 데이터 기반

---

## 2. 모델 아키텍처 분석

```
GLM-OCR (0.9B total)
├── CogViT Vision Encoder    (~400M params) → 학습 시 freeze 권장
├── Cross-Modal MLP Connector (소량)        → 학습 시 freeze 권장
└── GLM-0.5B Language Decoder (~500M params) → 이 부분만 학습
```

- **Vision Encoder (CogViT)**: 대규모 이미지-텍스트 데이터로 사전학습됨. freeze 하는 것이 안정적
- **Language Decoder (GLM-0.5B)**: 파인튜닝의 실질적 대상. 0.5B만 학습하므로 부담이 매우 적음
- **Multi-Token Prediction (MTP)**: 추론 가속용 기법으로, 학습 효율도 향상

핵심: 실제로 학습하는 파라미터는 0.9B가 아니라 **~0.5B (전체 파라미터)** 또는 **~수 MB (LoRA)** 수준이다.

---

## 3. 이미 존재하는 학습 인프라

**학습 코드를 직접 구현할 필요가 없다.** 이게 가장 큰 포인트다.

프로젝트에 이미 포함된 것들:
- `examples/finetune/glm_ocr_full_sft.yaml` - 전체 파라미터 파인튜닝 설정
- `examples/finetune/glm_ocr_lora_sft.yaml` - LoRA 파인튜닝 설정
- `examples/finetune/cosyn_chemical.json` - ShareGPT 형식 예제 데이터 (10개 샘플)
- LLaMA-Factory `glm_ocr` template 지원
- 상세한 한국어/중국어/영어 파인튜닝 가이드

학습 시작까지의 단계:
```bash
# 1. LLaMA-Factory 설치
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory && pip install -e .
pip install --upgrade transformers  # GLM-OCR 지원 버전 필요

# 2. 데이터를 ShareGPT 형식으로 준비 (JSON + 이미지)

# 3. 학습 시작 (LoRA 예시)
CUDA_VISIBLE_DEVICES=0 llamafactory-cli train glm_ocr_lora_sft.yaml
```

---

## 4. 하드웨어 비용 산정

### 4.1 LoRA 파인튜닝 (권장)

| 항목 | 스펙 |
|------|------|
| 최소 VRAM | 8 GB |
| 권장 GPU | RTX 3060 12GB / RTX 4060 8GB / A10 24GB |
| 학습 파라미터 | LoRA rank=8, 전체 linear layer |
| Batch size | 4 (per device) |
| 추정 학습 속도 | 소량 데이터(100~1000장) 기준 1시간 이내 (단일 GPU) |

**클라우드 비용 (LoRA):**
- AWS g5.xlarge (A10G 24GB): ~$1.0/hr → 1시간 = **~$1**
- RunPod RTX 4090: ~$0.4/hr → 1시간 = **~$0.4**
- Vast.ai RTX 3090: ~$0.2/hr → 1시간 = **~$0.2**

### 4.2 전체 파라미터 파인튜닝

| 항목 | 스펙 |
|------|------|
| 최소 VRAM | 24 GB |
| 권장 GPU | RTX 3090 / RTX 4090 / A100 |
| 학습 파라미터 | Language model 전체 (~0.5B) |
| Batch size | 4 (per device) |
| 추정 학습 속도 | 소량 데이터(100~1000장) 기준 1~3시간 (단일 GPU) |

**클라우드 비용 (Full):**
- AWS g5.xlarge (A10G 24GB): ~$1.0/hr → 3시간 = **~$3**
- RunPod RTX 4090: ~$0.4/hr → 3시간 = **~$1.2**

---

## 5. 소량 데이터 학습 전략 및 리스크

### 5.1 데이터 규모별 예상 시나리오

| 데이터 수 | 방법 | 예상 결과 | 리스크 |
|-----------|------|-----------|--------|
| 10~50장 | LoRA (rank=4~8) | 특정 도메인 포맷 적응 가능. 과적합 주의 | 높은 과적합 위험 |
| 50~200장 | LoRA (rank=8) | 안정적 도메인 적응. 범용성 유지 | 중간 |
| 200~1000장 | LoRA or Full | 유의미한 성능 개선 기대 | 낮음 |
| 1000장+ | Full fine-tuning | 전문 도메인에서 큰 폭의 성능 향상 | 매우 낮음 |

### 5.2 소량 데이터 시 권장 전략

1. **LoRA 사용 필수**: 소량 데이터에서 전체 파라미터 학습은 과적합 위험이 높음
2. **Learning rate 낮추기**: 기본값 1e-4 → 5e-5 또는 3e-5로 조정
3. **Epoch 수 조절**: 데이터가 50장 미만이면 1~2 epoch으로 제한
4. **Validation set 분리**: 최소 10~20%는 검증용으로 남겨둘 것
5. **Vision encoder freeze 유지**: CogViT는 반드시 동결 (이미 기본 설정)
6. **Data augmentation 고려**: OCR 특성상 회전, 노이즈, 해상도 변경 등 augmentation이 효과적

### 5.3 주요 리스크

- **Catastrophic forgetting**: 소량 학습 시 기존 범용 OCR 성능이 저하될 수 있음 → LoRA로 완화
- **과적합**: 10장 수준이면 학습 데이터를 그대로 외울 수 있음 → 정규화 필요
- **데이터 품질**: OCR 학습 데이터는 라벨링 품질이 결정적. 소량이라도 정확한 라벨이 중요

---

## 6. 엔지니어링 비용 (인건비 관점)

### 6.1 학습 코드 구현이 필요한 경우 (가정)

만약 LLaMA-Factory 통합이 없었다면:

| 작업 | 예상 공수 |
|------|-----------|
| 커스텀 DataLoader 구현 | 1~2일 |
| 학습 루프 구현 (optimizer, scheduler, mixed precision) | 2~3일 |
| LoRA 적용 (peft 라이브러리 통합) | 1일 |
| 분산 학습 설정 (DeepSpeed/FSDP) | 1~2일 |
| 검증/평가 파이프라인 | 1~2일 |
| 디버깅 및 안정화 | 2~3일 |
| **합계** | **8~13일 (시니어 기준)** |

### 6.2 실제 필요한 작업 (LLaMA-Factory 활용)

| 작업 | 예상 공수 |
|------|-----------|
| 환경 구축 (LLaMA-Factory + dependencies) | 2~4시간 |
| 데이터를 ShareGPT 형식으로 변환 | 2~8시간 (데이터 복잡도에 따라) |
| YAML 설정 튜닝 및 학습 실행 | 1~2시간 |
| 결과 평가 및 하이퍼파라미터 조정 | 4~8시간 |
| LoRA 병합 및 배포 테스트 | 1~2시간 |
| **합계** | **1~3일 (시니어 기준)** |

이게 핵심 차이다. LLaMA-Factory 통합 덕분에 **8~13일이 1~3일로 줄어든다.**

---

## 7. 데이터 준비 가이드

### 7.1 필요한 데이터 형식

```json
[
  {
    "messages": [
      {
        "role": "user",
        "content": "<image>Text Recognition:"
      },
      {
        "role": "assistant",
        "content": "인식된 텍스트 결과"
      }
    ],
    "images": [
      "your_dataset/image_001.png"
    ]
  }
]
```

### 7.2 Task별 Prompt

| Task | Prompt |
|------|--------|
| 텍스트 인식 | `<image>Text Recognition:` |
| 표 인식 | `<image>Table Recognition:` |
| 수식 인식 | `<image>Formula Recognition:` |
| 커스텀 | `<image>Your Custom Prompt:` |

### 7.3 라벨링 팁

- 텍스트 인식: 정확한 텍스트 전사가 핵심
- 표 인식: HTML 또는 Markdown 표 형식으로 라벨링
- 수식 인식: LaTeX 형식으로 라벨링
- 이미지 해상도: 최소 112x112, 최대 약 8448x8448 (모델 설정에 따라)

---

## 8. 최종 비용 요약

### 시나리오: 소량 데이터 (100~500장) LoRA 파인튜닝

| 비용 항목 | 금액 |
|-----------|------|
| 데이터 라벨링 (본인 보유 가정) | $0 |
| GPU 비용 (클라우드 1~3시간) | $0.5 ~ $3 |
| 엔지니어 공수 (1~3일) | 인건비에 따라 |
| **총 인프라 비용** | **< $5** |

### 시나리오: 자체 학습 코드 구현부터 한다면

| 비용 항목 | 금액 |
|-----------|------|
| 엔지니어 공수 (8~13일) | 인건비에 따라 |
| 디버깅용 GPU 비용 | $20 ~ $50 |
| 최종 학습 GPU 비용 | $1 ~ $5 |
| **총 인프라 비용** | **$20 ~ $55** |

---

## 9. 권장 사항

1. **바로 시작해도 된다.** LLaMA-Factory 통합이 이미 되어 있고, 예제 데이터셋도 10장짜리 소량 데이터다. 진입 장벽이 매우 낮다.

2. **LoRA부터 시작하라.** 8GB VRAM GPU면 충분하고, 과적합 위험도 낮다. 결과가 만족스럽지 않을 때만 전체 파라미터 학습으로 넘어가라.

3. **데이터 품질에 집중하라.** 0.9B 모델은 이미 충분히 학습된 상태다. 소량 데이터 파인튜닝에서는 데이터 100장의 품질이 1000장의 양보다 중요하다.

4. **기존 Prompt 형식을 유지하라.** `Text Recognition:`, `Table Recognition:` 등 기존 프롬프트를 그대로 사용하면 사전학습된 지식을 최대한 활용할 수 있다.

5. **평가 파이프라인을 먼저 구축하라.** 학습 전에 baseline 성능을 먼저 측정하고, 파인튜닝 후 비교할 수 있는 체계를 갖춰라. 그래야 개선 여부를 객관적으로 판단할 수 있다.
