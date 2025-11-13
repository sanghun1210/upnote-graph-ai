# UpNote RAG MCP Server - Quick Start Guide

로컬 프로토타입을 실행하는 방법입니다.

## 📋 사전 요구사항

- Python 3.11+
- AWS CLI 설정 완료
- S3에 UpNote 데이터 업로드 완료

## 🚀 설치 및 실행

### 1. 가상환경 설정

```bash
cd /home/shlee/git/upnote-graph-ai

# 가상환경 생성
python -m venv venv

# 가상환경 활성화
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows
```

### 2. 의존성 설치

```bash
pip install -r requirements.txt
```

**주요 패키지:**
- `boto3`: AWS S3 접근
- `pypdf`, `python-pptx`: 텍스트 추출
- `faiss-cpu`: 벡터 검색
- `sentence-transformers`: 로컬 임베딩
- `fastapi`, `uvicorn`: MCP 서버

### 3. 환경 변수 설정

```bash
cp .env.example .env

# .env 파일 편집
# AWS 설정 확인
nano .env
```

**필수 설정:**
```bash
AWS_PROFILE=default
AWS_REGION=ap-northeast-2
S3_BUCKET=upnote-knowledge-lake-767397789722
```

### 4. Phase 1: 텍스트 추출

S3에서 PDF, PPTX 파일의 텍스트를 추출합니다.

```bash
# 전체 파일 처리 (시간 소요)
python scripts/01_extract_texts.py

# 또는 테스트용으로 5개만 처리
python scripts/01_extract_texts.py --limit 5

# S3 업로드 없이 로컬만
python scripts/01_extract_texts.py --no-s3
```

**예상 시간:** 30-60분 (파일 수에 따라)

**결과:**
- `data/texts/*.md` - 추출된 텍스트 파일
- `data/texts/metadata.json` - 메타데이터

### 5. Phase 2: 문서 청킹

추출된 텍스트를 검색에 최적화된 청크로 분할합니다.

```bash
python scripts/02_chunk_documents.py

# 청크 크기 조정 (기본: 1000 단어)
python scripts/02_chunk_documents.py --chunk-size 1500 --overlap 300
```

**예상 시간:** 5-10분

**결과:**
- `data/chunks/chunks.json` - 청크 데이터
- `data/chunks/stats.json` - 통계

### 6. Phase 3: 임베딩 생성

청크를 벡터로 변환합니다.

```bash
# 로컬 모델 사용 (추천)
python scripts/03_generate_embeddings.py

# 또는 AWS Bedrock 사용 (비용 발생)
python scripts/03_generate_embeddings.py --bedrock
```

**예상 시간:**
- 로컬 모델: 5-15분
- Bedrock: 10-30분 + 비용 ~$0.10

**결과:**
- `data/embeddings/embeddings.npy` - 벡터 임베딩
- `data/embeddings/metadata.json` - 메타데이터

### 7. Phase 4: FAISS 인덱스 구축

벡터 검색 인덱스를 구축합니다.

```bash
python scripts/04_build_faiss_index.py

# 큰 데이터셋의 경우 IVF 인덱스 사용
python scripts/04_build_faiss_index.py --index-type ivf
```

**예상 시간:** 1-5분

**결과:**
- `data/index/upnote.index` - FAISS 인덱스
- `data/index/metadata.json` - 메타데이터
- `data/index/index_info.json` - 인덱스 정보

### 8. MCP 서버 실행

#### HTTP 모드 (개발/테스트)

```bash
cd mcp-server
python -m src.main --mode http --host 0.0.0.0 --port 8000

# 또는 uvicorn 직접 사용
uvicorn src.main:app --reload --host 0.0.0.0 --port 8000
```

서버 실행 후:
- Health Check: http://localhost:8000/health
- API Docs: http://localhost:8000/docs

#### Stdio 모드 (Claude Desktop 연동)

```bash
cd mcp-server
python -m src.main --mode stdio
```

## 🧪 테스트

### 1. Health Check

```bash
curl http://localhost:8000/health
```

**예상 응답:**
```json
{
  "status": "healthy",
  "retriever": "initialized",
  "index_stats": {
    "total_vectors": 500,
    "total_chunks": 500,
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "index_dimension": 384
  }
}
```

### 2. MCP 요청 테스트

```bash
curl -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {}
  }'
```

**예상 응답:**
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [
      {
        "name": "search_notes",
        "description": "UpNote에서 관련 노트를 검색합니다..."
      }
    ]
  }
}
```

### 3. 노트 검색 테스트

```bash
curl -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {
      "name": "search_notes",
      "arguments": {
        "query": "삼성 C&T Landing Zone",
        "top_k": 3
      }
    }
  }'
```

## 🔗 Claude Desktop 연동

### 설정 파일 수정

```bash
# macOS
nano ~/Library/Application\ Support/Claude/claude_desktop_config.json

# Linux
nano ~/.config/Claude/claude_desktop_config.json
```

**설정 내용:**
```json
{
  "mcpServers": {
    "upnote": {
      "command": "python",
      "args": [
        "/home/shlee/git/upnote-graph-ai/mcp-server/src/main.py",
        "--mode",
        "stdio"
      ],
      "env": {
        "PYTHONPATH": "/home/shlee/git/upnote-graph-ai/mcp-server"
      }
    }
  }
}
```

### Claude Desktop 재시작

설정 파일 저장 후 Claude Desktop을 재시작합니다.

### 테스트

Claude Desktop에서:

```
"내 UpNote에서 삼성 C&T 프로젝트 관련 내용 찾아줘"
```

Claude가 자동으로 `search_notes` 도구를 호출하여 검색 결과를 보여줍니다.

## 📊 디렉토리 구조 (완료 후)

```
upnote-graph-ai/
├── data/
│   ├── texts/           # 추출된 텍스트 (42개)
│   ├── chunks/          # 청킹 결과 (~500개)
│   ├── embeddings/      # 벡터 임베딩 (100MB)
│   └── index/           # FAISS 인덱스 (50MB)
├── scripts/             # 데이터 처리 스크립트
├── mcp-server/          # MCP 서버
│   └── src/
│       ├── main.py      # FastAPI 서버
│       ├── mcp/         # MCP 프로토콜
│       └── rag/         # RAG 검색
└── venv/                # 가상환경
```

## 🐛 문제 해결

### 1. "pypdf not installed" 에러

```bash
pip install pypdf python-pptx python-docx
```

### 2. "sentence-transformers not installed" 에러

```bash
pip install sentence-transformers
```

### 3. FAISS 로드 실패

```bash
# CPU 버전 재설치
pip uninstall faiss-cpu
pip install faiss-cpu==1.7.4
```

### 4. S3 접근 에러

```bash
# AWS 자격증명 확인
aws configure list
aws s3 ls s3://upnote-knowledge-lake-767397789722/
```

### 5. 메모리 부족

청크 크기를 줄이거나 배치 크기를 줄입니다:

```bash
python scripts/03_generate_embeddings.py --batch-size 16
```

## 📚 다음 단계

✅ 로컬 프로토타입 완성!

이제 다음 중 선택:

1. **로컬에서 계속 사용**
   - Claude Desktop 연동 활용
   - 정기적으로 인덱스 업데이트

2. **AWS ECS Fargate 배포**
   - Docker 컨테이너화
   - CDK로 인프라 구축
   - HTTP/SSE로 원격 접근

3. **고도화**
   - Reranking 추가
   - 하이브리드 검색 (벡터 + 키워드)
   - 캐싱 (Redis)
   - 멀티모달 (이미지 검색)

## 💡 팁

- **정기적 업데이트:** UpNote에 새 파일 추가 시 Phase 1-4 재실행
- **성능 향상:** `--index-type hnsw` 사용 (더 빠른 검색)
- **비용 절감:** 로컬 모델 사용 (Bedrock 대신)
- **디버깅:** `--no-s3` 옵션으로 로컬만 테스트

## 📞 지원

문제가 발생하면:
1. 로그 확인
2. Health Check 엔드포인트 확인
3. 인덱스 파일 존재 확인

---

**즐거운 지식 검색 되세요! 🚀**
