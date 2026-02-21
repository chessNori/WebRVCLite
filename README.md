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
 /rvc_lite_project  
  &ensp;├── pyproject.toml&ensp;&ensp;&ensp;&ensp;# uv 패키지 및 프로젝트 설정  
  &ensp;├── uv.lock&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# 의존성 버전 고정 파일  
  &ensp;├── .gitignore&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# (직접 작성하실 파일)  
  &ensp;├── README.md&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# 프로젝트 개요 및 로컬 실험 기록 (MD 형식)  
  &ensp;│  
  &ensp;├── main.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# [엔트리 포인트] 실시간 오디오 스트림 및 UI 실행  
  &ensp;├── app.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# [Web UI 엔트리 포인트] Gradio 서버 실행 스크립트  
  &ensp;│  
  &ensp;├── /audio_io&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# 1. 오디오 입출력 파이프라인  
  &ensp;│   ├── \_\_init\_\_.py  
  &ensp;│   └── stream.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# 마이크 버퍼링 및 콜백 로직 __(가장 먼저 짤 코드!)__  
  &ensp;│  
  &ensp;├── /shared&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# 2. 공통 유틸리티 및 신호 처리 함수  
  &ensp;│   ├── \_\_init\_\_.py  
  &ensp;│   ├── dsp.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# STFT, iSTFT, Windowing 등 신호 처리 함수  
  &ensp;│   └── utils.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# 오디오 파일 로드/세이브, 로깅 등  
  &ensp;│  
  &ensp;├── /aec&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# 3. 에코 캔슬링 모듈 (인터페이스 기반)  
  &ensp;│   ├── \_\_init\_\_.py  
  &ensp;│   ├── base_aec.py&ensp;&ensp;&ensp;&ensp;# AEC 부모 클래스 껍데기  
  &ensp;│   ├── nlms_aec.py&ensp;&ensp;&ensp;&ensp;# 전통적 Adaptive Filter  
  &ensp;│   └── daf_aec.py&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# Deep Adaptive Filter (다음 타겟)  
  &ensp;│  
  &ensp;├── /voice_changer&ensp;&ensp;&ensp;# 4. 음성 변조 모듈 (향후 추가될 RVC/VITS 모듈)  
  &ensp;│   ├── \_\_init\_\_.py  
  &ensp;│   └── base_vc.py  
  &ensp;│  
  &ensp;├── /training&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# 5. PyTorch Lightning 학습 스크립트 모음  
  &ensp;│   ├── \_\_init\_\_.py  
  &ensp;│   ├── dataset.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# pyroomacoustics 기반 RIR/데이터셋 생성기  
  &ensp;│   └── train_daf.py&ensp;&ensp;&ensp;&ensp;&nbsp;# 향후 DAF 모델 학습 실행 스크립트  
  &ensp;│  
  &ensp;├── /web_ui&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&nbsp;# 6. Gradio UI 모듈  
  &ensp;│   ├── \_\_init\_\_.py  
  &ensp;│   ├── layout.py&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# 화면 디자인 구성 (드롭다운, 슬라이더, 버튼 등)  
  &ensp;│   └── handlers.py&ensp;&ensp;&ensp;&ensp;&nbsp;# UI 이벤트 발생 시 백엔드(파이프라인)를 호출하는 로직  
  &ensp;│  
  &ensp;├── /checkpoints&ensp;&ensp;&ensp;&ensp;&nbsp;# 7. 모델 가중치 저장소  
  &ensp;│  
  &ensp;└── /datasets&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;&ensp;# 8. 데이터셋 저장소   