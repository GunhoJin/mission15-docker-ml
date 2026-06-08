# Mission 15: Docker 기반 머신러닝 워크플로우

학생 성적 예측 모델을 Docker 컨테이너 기반으로 구현한 협업 머신러닝 프로젝트입니다.

## 프로젝트 구조

```
mission15-docker-ml/
├── researcher1/
│   ├── train.py              # 데이터 전처리 및 모델 학습 자동화 스크립트
│   ├── Dockerfile            # 연구자 1 이미지 빌드 파일
│   └── README.md
├── researcher2/
│   ├── docker-compose.yml    # 두 컨테이너 오케스트레이션
│   ├── inference.ipynb       # 모델 추론 노트북
│   ├── shared/               # 볼륨 공유 폴더
│   └── inference/            # 결과 저장 폴더
├── report/
│   └── Mission15_Report_2Team_GunHo.pdf  # 최종 보고서
└── README.md
```

## 주요 기능

### 연구자 1: 모델 학습
- **데이터**: 학생 성적 데이터 (7,000 훈련, 3,000 테스트)
- **특성**: Hours Studied, Previous Scores, Extracurricular Activities, Sleep Hours, Sample Question Papers Practiced
- **모델**: Random Forest (RMSE: 0.9504, R²: 0.9975)
- **출력**: model.pkl

### 연구자 2: 모델 추론
- Docker Hub에서 연구자 1의 이미지 로드
- 저장된 모델로 테스트 데이터 예측
- 결과를 result.csv로 저장

## 기술 스택

| 컴포넌트 | 기술 |
|---------|------|
| 기본 이미지 | python:3.10-slim |
| 데이터 처리 | pandas 2.0.3, numpy 1.24.3 |
| 머신러닝 | scikit-learn 1.3.0 |
| 모델 저장 | pickle |
| 오케스트레이션 | Docker Compose v3.8 |
| 노트북 | jupyter/base-notebook:python-3.10 |

## 설치 및 실행

### 사전 요구사항
- Docker & Docker Compose
- Python 3.10 (로컬 개발용)
- Git

### 연구자 1: 모델 학습

```bash
cd researcher1

# 이미지 빌드
docker build -t mission15-researcher1:latest .

# 컨테이너 실행 (dataset 마운트)
docker run -v ${PWD}/../dataset:/app/dataset -v ${PWD}/output:/app/output mission15-researcher1:latest

# Docker Hub에 푸시 (선택사항)
docker tag mission15-researcher1:latest <username>/mission15-researcher1:latest
docker push <username>/mission15-researcher1:latest
```

### 연구자 2: 모델 추론

```bash
cd researcher2

# 필요한 폴더 생성
mkdir shared inference

# docker-compose 실행
docker-compose up

# Jupyter 접속
# http://127.0.0.1:8888/lab

# inference.ipynb 실행
# 결과: inference/result.csv
```

## 결과

### 모델 성능
- **최적 모델**: Random Forest
- **훈련 RMSE**: 0.9504
- **훈련 R²**: 0.9975
- **예측 샘플**: 3,000개

### 추론 결과
- **예측값 범위**: 12.09 ~ 98.47
- **평균 예측값**: 55.58
- **표준편차**: 19.27
- **출력 파일**: result.csv (66KB)

## 주요 특징

1. **재현성**: 정확한 버전 고정으로 환경 일관성 보장
2. **협업**: Docker Hub를 통한 모델 공유
3. **확장성**: 새로운 데이터나 모델 쉽게 추가 가능
4. **자동화**: train.py로 전체 파이프라인 자동화

## Docker Hub

**이미지**: https://hub.docker.com/r/ghjin/mission15-researcher1

```bash
docker pull ghjin/mission15-researcher1:latest
```

## 파일 설명

### train.py
- 데이터 로드 및 전처리
- 모델 학습 (Linear Regression, Random Forest, Gradient Boosting)
- 모델 성능 평가
- model.pkl 저장

### Dockerfile
- Python 3.10 기반
- 필요한 패키지 설치
- train.py 자동 실행

### docker-compose.yml
- researcher1: 모델 학습 컨테이너
- jupyter: 추론 실행 컨테이너
- shared volume: model.pkl, test.csv 공유

### inference.ipynb
- model.pkl 로드
- 데이터 전처리
- 모델 예측
- result.csv 저장

## 보고서

최종 보고서(`Mission15_Report_2Team_GunHo.pdf`)에는 다음이 포함됩니다:
- 프로젝트 개요
- Docker Hub URL
- 연구자 1 데이터 분석 결과
- 코드 아키텍처 및 구현 전략
- 결론

## 작성자

- **팀명**: 2팀
- **학생**: 진건호 (ghjin)
- **작성일**: 2026년 6월 8일

## 라이선스

MIT License

## 참고사항

- 모델 파일(*.pkl)은 .gitignore에 포함되어 커밋되지 않습니다
- Docker Hub 이미지에는 모든 의존성이 포함되어 있습니다
- 로컬 개발 시 Python 3.10 가상환경 사용을 권장합니다
