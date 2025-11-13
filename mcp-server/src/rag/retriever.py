"""
RAG Retriever

FAISS 인덱스를 사용하여 관련 문서를 검색합니다.
"""

import os
import json
import numpy as np
import faiss
import boto3
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime


class RAGRetriever:
    """RAG 검색 엔진"""

    def __init__(
        self,
        index_path: Optional[str] = None,
        metadata_path: Optional[str] = None,
        use_bedrock: bool = False
    ):
        """
        Args:
            index_path: FAISS 인덱스 파일 경로
            metadata_path: 메타데이터 JSON 파일 경로
            use_bedrock: Bedrock 사용 여부 (False면 로컬 모델)
        """
        self.index = None
        self.metadata = None
        self.chunks = []
        self.use_bedrock = use_bedrock

        # 환경 변수
        self.embedding_model = os.getenv(
            'EMBEDDING_MODEL',
            'sentence-transformers/all-MiniLM-L6-v2'
        )

        # 인덱스 및 메타데이터 로드
        if index_path and metadata_path:
            self.load_index(index_path, metadata_path)

    def load_index(self, index_path: str, metadata_path: str):
        """FAISS 인덱스 및 메타데이터 로드"""
        print(f"📂 Loading FAISS index from {index_path}")

        # FAISS 인덱스 로드
        self.index = faiss.read_index(index_path)
        print(f"✓ Loaded index with {self.index.ntotal:,} vectors")

        # 메타데이터 로드
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)

        self.chunks = self.metadata.get('chunks', [])
        print(f"✓ Loaded metadata for {len(self.chunks)} chunks")

        # 임베딩 모델 로드 (로컬 모델 사용 시)
        if not self.use_bedrock:
            self._load_local_model()

    def _load_local_model(self):
        """로컬 sentence-transformers 모델 로드"""
        try:
            from sentence_transformers import SentenceTransformer
            print(f"🔧 Loading embedding model: {self.embedding_model}")
            self.model = SentenceTransformer(self.embedding_model)
            print(f"✓ Model loaded")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )

    async def load_from_s3(self, bucket: str, prefix: str):
        """S3에서 인덱스 및 메타데이터 로드"""
        print(f"📂 Loading from S3: s3://{bucket}/{prefix}")

        s3 = boto3.client('s3')
        temp_dir = Path('/tmp/upnote-rag')
        temp_dir.mkdir(exist_ok=True)

        # FAISS 인덱스 다운로드
        index_file = temp_dir / 'upnote.index'
        s3.download_file(bucket, f"{prefix}upnote.index", str(index_file))
        print(f"✓ Downloaded index")

        # 메타데이터 다운로드
        metadata_file = temp_dir / 'metadata.json'
        s3.download_file(bucket, f"{prefix}metadata.json", str(metadata_file))
        print(f"✓ Downloaded metadata")

        # 로드
        self.load_index(str(index_file), str(metadata_file))

    def _generate_embedding(self, text: str) -> np.ndarray:
        """텍스트 임베딩 생성"""
        if self.use_bedrock:
            return self._generate_embedding_bedrock(text)
        else:
            return self._generate_embedding_local(text)

    def _generate_embedding_local(self, text: str) -> np.ndarray:
        """로컬 모델로 임베딩 생성"""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32).reshape(1, -1)

    def _generate_embedding_bedrock(self, text: str) -> np.ndarray:
        """Bedrock으로 임베딩 생성"""
        bedrock = boto3.client(
            'bedrock-runtime',
            region_name=os.getenv('BEDROCK_REGION', 'us-east-1')
        )

        response = bedrock.invoke_model(
            modelId=os.getenv('BEDROCK_MODEL_ID', 'amazon.titan-embed-text-v2:0'),
            body=json.dumps({"inputText": text})
        )

        result = json.loads(response['body'].read())
        embedding = np.array([result['embedding']], dtype=np.float32)
        return embedding

    async def search(
        self,
        query: str,
        top_k: int = 5,
        threshold: Optional[float] = None
    ) -> List[Dict]:
        """
        쿼리로 관련 문서 검색

        Args:
            query: 검색 쿼리
            top_k: 반환할 결과 수
            threshold: 최소 유사도 임계값 (선택)

        Returns:
            검색 결과 리스트
        """
        if self.index is None:
            raise ValueError("Index not loaded. Call load_index() first.")

        # 쿼리 임베딩 생성
        query_embedding = self._generate_embedding(query)

        # FAISS 검색
        distances, indices = self.index.search(query_embedding, top_k)

        # 결과 조합
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= len(self.chunks):
                continue

            # 유사도 점수 계산 (L2 거리 -> 유사도)
            # L2 거리가 작을수록 유사함
            score = 1 / (1 + dist)

            # 임계값 필터링
            if threshold and score < threshold:
                continue

            chunk = self.chunks[idx].copy()
            chunk['score'] = float(score)
            chunk['distance'] = float(dist)
            results.append(chunk)

        return results

    async def get_full_document(self, file_id: str) -> Dict:
        """
        파일 ID로 전체 문서 내용 가져오기

        Args:
            file_id: 파일 ID

        Returns:
            문서 정보 딕셔너리
        """
        # 해당 파일의 모든 청크 찾기
        file_chunks = [
            c for c in self.chunks
            if c.get('file_id') == file_id
        ]

        if not file_chunks:
            return {
                "error": f"File not found: {file_id}",
                "file_id": file_id
            }

        # 청크를 순서대로 정렬
        file_chunks.sort(key=lambda x: x.get('chunk_index', 0))

        # 전체 텍스트 결합
        full_text = "\n\n".join([c['text'] for c in file_chunks])

        # 메타데이터
        first_chunk = file_chunks[0]

        return {
            "file_id": file_id,
            "filename": first_chunk.get('filename', 'unknown'),
            "file_type": first_chunk.get('file_type', 'unknown'),
            "source": first_chunk.get('source', ''),
            "total_chunks": len(file_chunks),
            "text": full_text,
            "chunks": file_chunks
        }

    async def list_all_files(self) -> List[Dict]:
        """모든 파일 목록 반환"""
        # 파일별로 그룹화
        files_dict = {}

        for chunk in self.chunks:
            file_id = chunk.get('file_id')
            if file_id not in files_dict:
                files_dict[file_id] = {
                    "file_id": file_id,
                    "filename": chunk.get('filename', 'unknown'),
                    "file_type": chunk.get('file_type', 'unknown'),
                    "source": chunk.get('source', ''),
                    "chunk_count": 0
                }
            files_dict[file_id]['chunk_count'] += 1

        return list(files_dict.values())

    async def get_tags(self) -> List[str]:
        """모든 태그 추출 (추후 구현)"""
        # UpNote에서 태그 정보를 추출했다면 여기서 반환
        # 현재는 빈 리스트 반환
        return []

    def get_stats(self) -> Dict:
        """인덱스 통계"""
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "total_chunks": len(self.chunks),
            "embedding_model": self.embedding_model,
            "use_bedrock": self.use_bedrock,
            "index_dimension": self.index.d if self.index else 0,
        }
