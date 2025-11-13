# UpNote Knowledge Graph & RAG System

UpNote 노트를 RAG 시스템으로 변환하고 MCP 서버로 Claude에 연결하는 프로젝트

## 🎯 목표

1. UpNote 데이터를 S3에 저장
2. 텍스트 추출 및 벡터 인덱싱
3. RAG 검색 시스템 구축
4. MCP 서버로 Claude Desktop 연동

## 📁 프로젝트 구조

```
upnote-graph-ai/
├── scripts/              # 데이터 처리 스크립트
│   ├── 01_extract_texts.py
│   ├── 02_chunk_documents.py
│   ├── 03_generate_embeddings.py
│   └── 04_build_faiss_index.py
├── mcp-server/          # MCP 서버
│   └── src/
│       ├── main.py
│       ├── mcp/         # MCP 프로토콜
│       ├── rag/         # RAG 파이프라인
│       └── tools/       # MCP Tools
├── data/                # 로컬 데이터 (gitignore)
│   ├── raw/
│   ├── texts/
│   ├── chunks/
│   ├── embeddings/
│   └── index/
└── tests/               # 테스트
```

## 🚀 Quick Start

### 1. 환경 설정

```bash
# 가상환경 생성
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 의존성 설치
pip install -r requirements.txt

# 환경 변수 설정
cp .env.example .env
# .env 파일을 편집하여 AWS 설정 입력
```

### 2. Phase 1: 데이터 준비

```bash
# S3에서 텍스트 추출
python scripts/01_extract_texts.py

# 문서 청킹
python scripts/02_chunk_documents.py
```

### 3. Phase 2: 임베딩 및 인덱스 구축

```bash
# 임베딩 생성 (로컬 모델 사용)
python scripts/03_generate_embeddings.py

# FAISS 인덱스 구축
python scripts/04_build_faiss_index.py
```

### 4. Phase 3: MCP 서버 실행

```bash
# 로컬 서버 실행
cd mcp-server
uvicorn src.main:app --reload

# 또는 직접 실행
python -m src.main
```

## 📊 현재 상태

- [x] S3 버킷 생성 및 데이터 업로드 (942개 파일)
- [ ] 텍스트 추출 스크립트
- [ ] 임베딩 및 인덱스 구축
- [ ] MCP 서버 구현
- [ ] Claude Desktop 연동

## 🔧 설정

### AWS 설정

```bash
aws configure --profile default
# AWS Access Key ID, Secret Access Key, Region 입력
```

### S3 버킷 구조

```
s3://upnote-knowledge-lake-767397789722/
├── 01-raw/              # 원본 파일
├── 02-texts/            # 추출된 텍스트
├── 03-chunks/           # 청킹된 문서
└── 04-embeddings/       # 임베딩 및 FAISS 인덱스
```

## 📚 문서

- [아키텍처 설계](docs/architecture.md)
- [Phase별 가이드](docs/phases.md)
- [MCP 서버 API](docs/mcp-api.md)

## 🤝 기여

이 프로젝트는 개인 프로젝트입니다.

## 📝 라이센스

MIT License
