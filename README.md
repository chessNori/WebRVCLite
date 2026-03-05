바이브 코딩을 해보자!
=================
Web RVC Lite 만들기
------------------
석사 과정 동안 감명 깊게 봤던 프로젝트 중 하나인 WebRVC-Project를 ~~바이브 코딩으로~~  
내 손으로 만들어보자.  
https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/docs/kr/README.ko.md  

### 1. 개발 환경 구성
- 일단 python 3.12.12로 진행
- uv가 그렇게 좋다고 하니 의존성 관리는 일단 uv 사용
- 그냥 pytorch lightning 써보고 싶었으니까 pytorch lightning 써보자
- 그냥 tensorboard 써보고 싶었으니까 tensorboard 써보자(neptune ai 안녕ㅠㅠ)

### 2. 디렉토리 구성
```text
rvc_lite_project/
├── pyproject.toml            # uv 패키지 및 프로젝트 설정
├── uv.lock                   # 의존성 버전 고정 파일
├── .gitignore                # (직접 작성하실 파일)
├── README.md                 # 프로젝트 개요 및 로컬 실험 기록 (MD 형식)
│
├── main.py                   # [엔트리 포인트] 실시간 오디오 스트림 및 UI 실행
├── app.py                    # [Web UI 엔트리 포인트] Gradio 서버 실행 스크립트
│
├── audio_io/                 # 오디오 입출력 파이프라인
│   ├── __init__.py
│   └── stream.py             # 마이크 버퍼링 및 콜백 로직 (가장 먼저 짤 코드!)
│
├── shared/                   # 공통 유틸리티 및 신호 처리 함수
│   ├── __init__.py
│   ├── dsp.py                # STFT, iSTFT, Windowing 등 신호 처리 함수
│   └── utils.py              # 오디오 파일 로드/세이브, 로깅 등
│
├── afc/                      # 피드백 캔슬링 모듈 (인터페이스 기반)
│   ├── __init__.py
│   ├── base_afc.py           # AFC 부모 클래스 껍데기
│   └── nlms_afc.py           # 전통적 Adaptive Filter (2026.03.05 update!!!)
│
├── aec/                      # 에코 캔슬링 모듈 (향후 추가될 AEC 모듈)
│   ├── __init__.py
│   ├── base_aec.py           # AEC 부모 클래스 껍데기
│   ├── nlms_aec.py           # 전통적 Adaptive Filter
│   └── daf_aec.py            # Deep Adaptive Filter
│
├── voice_changer/            # 음성 변조 모듈 (향후 추가될 RVC/VITS 모듈)
│   ├── __init__.py
│   └── base_vc.py
│
├── training/                 # PyTorch Lightning 학습 스크립트 모음
│   ├── __init__.py
│   ├── dataset.py            # pyroomacoustics 기반 RIR/데이터셋 생성기
│   └── train_daf.py          # 향후 DAF 모델 학습 실행 스크립트
│
├── web_ui/                   # Gradio UI 모듈
│   ├── __init__.py
│   ├── layout.py             # 화면 디자인 구성 (드롭다운, 슬라이더, 버튼 등)
│   └── handlers.py           # UI 이벤트 발생 시 백엔드(파이프라인)를 호출하는 로직
│
├── checkpoints/              # 모델 가중치 저장소
│
└── datasets/                 # 데이터셋 저장소
```

### 3. 실험 결과 정리
#### 3.1 NLMS based AFC<br>(pass through, delay tuning,<br>residual echo suppressor (RES), double-talk detector (DTD))

<p align="left">
<img src="./test_rec_data/nlms_afc/bipass_out.png" style="margin-right: 10px" align="left" height="150">
<img src="./test_rec_data/nlms_afc/afc_w_delay_out.png" align="center" height="150">
<br> - pass through (right), w/ delay tuning (left)
</p>

<p align="left">
<img src="./test_rec_data/nlms_afc/afc_w_res_out.png" style="margin-right: 10px" align="left" height="150">
<img src="./test_rec_data/nlms_afc/afc_w_dtd_out.png" align="center" height="150">
<br>- w/ RES (right), w/ DTD (left) 
</p>
