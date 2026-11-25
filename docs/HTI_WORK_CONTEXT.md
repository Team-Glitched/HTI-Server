# 나락락 HTI 작업 컨텍스트

나락락은 사용자가 레이어를 더해 곡을 만드는 협업 작곡 앱이다. HTI는 단선율 허밍이나 반주 없는 노래를 MIDI 노트로 바꾸는 별도 FastAPI 서버다. 사용자는 작곡 화면에서 녹음하고 변환한 뒤 피아노롤에서 노트를 편집한다. 작업의 목표는 변환 후 직접 수정해야 하는 노트를 줄이는 것이다.

## 앱에서 변환까지

1. 프론트엔드는 녹음을 WAV로 준비해 Spring의 `POST /api/v1/projects/{projectId}/hti-transform`으로 보낸다.
2. Spring은 프로젝트의 BPM·PPQ와 오디오를 HTI의 `POST /api/v1/clips/{clipId}/hti-transform`에 multipart로 전달한다.
3. HTI는 FFmpeg 디코딩, 음높이·발성·시작점 추론, 노트 분할을 거쳐 `durationTick`과 `midiNotes`가 담긴 JSON을 반환한다.
4. 프론트엔드는 반환된 노트로 사용자가 선택한 악기의 MIDI 초안을 만들고 피아노롤을 연다.

## 코드 진입점

- `app/main.py` · 진입점: 환경변수 설정, 모델 로딩, 라우터 등록
- `app/load_env.py` · 환경변수(`HTI_*`) 읽기와 검증
- `app/model_manager.py` · 기본 엔진과 체크포인트 로딩, 모델 관리
- `app/router.py` · HTTP 요청 검증, 변환 실행과 결과 저장
- `app/convert/infrastructure/ffmpeg_audio_decoder.py` · 오디오 디코딩
- `app/convert/infrastructure/neural_pitch_extractor.py` · v4 모델 추론과 보정 적용
- `app/models/hti_vocal/` · 모델 구조, 특징 추출, 발성·음높이 후처리(학습 저장소와 공유)
- `app/convert/application/transcribe.py` · 프레임을 노트로 묶고 MIDI tick으로 변환
- `tests/` · 테스트. `python -m unittest discover -s tests -v`로 실행한다.

## 유지할 계약

기본 엔진 `hti-vocal-neural-v4`와 `app/models/hti_vocal/weights/humtrans-max-v4-factorized/vocal-v4-final.pt`를 유지한다. 체크포인트 SHA-256은 `5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`이다. 재학습, 파인튜닝, 가중치 변경, 체크포인트 교체 없이 입력 검사와 추론 전후 처리 범위에서 개선한다. 기존 API 경로, multipart 필드, 응답 형태를 유지한다.

## 이전 측정과 검증 기준

- 저장소 기본 v4에서 테스트 44개가 통과했고 실제 WAV 변환도 성공했다.
- 합성 멜로디 36개 중 저음 48음에서 38음이 한 옥타브 높았다. 완전 무음 6개는 모두 노트가 2개씩 나왔다.
- 별도 HumTrans 실제 허밍 20개에서는 음높이 정확도 38.2%, 옥타브를 무시한 음이름 정확도 39.4%, 발성 F1 73.2%였다. 최종 MIDI 노트 F1은 18.0%였으며 같은 음높이와 시작 오차 120ms 이내를 일치로 계산했다. 원본 MIDI 라벨의 타이밍 오차가 영향을 줄 수 있다.
- 저장소의 별도 보정 라벨 테스트 50개에는 음높이 정확도 55.8%가 기록돼 있다. 위 20개와 표본 및 라벨이 다르다.
- 로컬 Spring 경유 요청의 502는 HTTP/1.1을 명시했을 때 사라졌다. Spring 연결 설정에서 확인할 항목이다. HTI 품질은 직접 변환한 결과로 비교한다.

이 관찰을 가설로 사용한다. 실패가 디코딩, 발성 검출, 음높이 추론, 노트 분할, 라벨 정렬 중 어디서 처음 발생하는지 보고 작업 순서를 정한다. 기존 재현 사례보다 영향이 큰 원인이 발견되면 측정 근거와 함께 설명한다.

같은 입력으로 기준선과 후보를 비교한다. 품질 지표에는 음높이 정확도, 발성 재현율과 F1, 최종 MIDI 노트 F1을 포함한다. 무음·잡음에서 나온 노트 수, 조용한 허밍과 의도적으로 반복한 음의 보존, 처리 시간도 확인한다. 임계값 선택에는 별도 검증 데이터를 쓰고 최종 평가 표본은 비교에만 쓴다.

이전 평가 파일은 같은 컴퓨터에 남아 있다면 `/tmp/narackrock-qa.Kf8sSJ/humtrans-eval/`과 `/tmp/narackrock-qa.Kf8sSJ/evaluate_hti_now.py`에서 확인할 수 있다. 임시 파일이 없다면 재현한 입력과 실제 검증 범위를 결과 문서에 적는다. 공개 허밍 원본은 저장소에 추가하지 않는다.

## 작업 결과와 배포

별도 브랜치에서 작업한다. 진단 근거, 새로 발견한 문제, 적용·보류한 후보, 수정 전후 지표, 실행한 테스트와 재현 명령은 [HTI-Training](https://github.com/Team-Glitched/HTI-Training)의 `docs/`에 평가 보고서로 기록한다. 체크포인트 체크섬, `/health`의 실제 엔진, WAV 변환 응답도 확인한다.

Dockerfile은 기존 체크포인트를 새 서버 이미지에 포함한다. 운영 반영은 HTI 이미지 빌드·배포 이후에 이루어진다. 배포 후 `/health`를 확인하고 앱에서 녹음 → 변환 → 피아노롤까지 점검한다. GitHub 푸시와 운영 배포는 프로젝트 담당자가 진행한다.
