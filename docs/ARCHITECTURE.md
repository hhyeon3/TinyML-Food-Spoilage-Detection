# Architecture — TinyML Food Spoilage Detection

## 1. 시스템 요구사항
- VOC 관련 환경 센서만으로 음식 상태를 간접 추정
- 클래스: 신선(0), 부패(1), 공기(2)
- MCU 자체에서 정규화·특징 생성·추론·판별 안정화 수행
- PC 연결 없이 동작 가능한 시제품

## 2. 사용 하드웨어
- ESP32-S3 MCU
- BME688: IAQ, CO2eq, VOCeq, Temperature, Humidity, Gas Resistance
- MQ-135: 아날로그 센서값
- 음성 안내 모듈 등 사용자 출력부 (팀 공동 시스템)

## 3. Feature Engineering

기본 센서 벡터 `x`는 7개 요소로 구성됩니다.

- BME688 6개 특성
- MQ-135 아날로그 1개 특성

공기 상태의 평균값을 `b`로 놓으면 학습·추론에 사용한 입력 벡터는 다음과 같습니다.

```text
Features = concat(x, x - b, x / b)
          = 7 + 7 + 7
          = 21 dimensions
```

실제 구현에서는 분모가 매우 작은 경우의 안정화가 필요하므로, 원본 코드를 업로드할 때 분모 처리 및 Baseline 수집 규칙도 함께 공개할 예정입니다.

## 4. 모델 구조

```mermaid
flowchart LR
    A[21 features] --> B[Dense 64 ReLU]
    B --> C[Dense 32 ReLU]
    C --> D[Dense 16 ReLU]
    D --> E[Dense 3 Softmax]
    E --> F[Fresh / Spoiled / Air]
```

학습에는 Batch Normalization과 Dropout을 추가하여 안정화 및 과적합 억제를 시도했습니다.

## 5. 포팅 파이프라인

```mermaid
flowchart LR
    A[PC 데이터] --> B[Baseline + StandardScaler]
    B --> C[Keras MLP 학습]
    C --> D[TFLite 변환]
    D --> E[C array model header]
    B --> F[Scaler mean / scale header]
    E --> G[ESP32-S3 firmware]
    F --> G
    G --> H[10회 예측 다수결]
```

**중요:** MCU에서 모델을 호출하기 전 21개 특징을 PC 학습과 동일한 정규화 파라미터로 변환하는 것이 핵심입니다.

## 6. HW–FW–Test 개발 과정
1. 센서 연결 및 공기·식품 상태 측정
2. 7개 기본 특징과 상태 라벨 데이터 정리
3. Baseline 상대 특징 14개 추가 및 정규화
4. TensorFlow/Keras에서 MLP 학습
5. TensorFlow Lite 파일 및 C 배열 생성
6. ESP32-S3의 특징 생성·정규화·추론·다수결 로직 구현
7. 신선/부패/공기 시료로 장치 단독 동작 검증
