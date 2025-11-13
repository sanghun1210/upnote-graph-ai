#!/usr/bin/env python3
"""
FAISS 인덱스 구축 스크립트

생성된 임베딩으로 FAISS 인덱스를 구축합니다.
"""

import os
import sys
import json
import boto3
import numpy as np
import faiss
from pathlib import Path
from datetime import datetime
from typing import Dict

from dotenv import load_dotenv
load_dotenv()

# AWS 설정
S3_BUCKET = os.getenv('S3_BUCKET', 'upnote-knowledge-lake-767397789722')
AWS_REGION = os.getenv('AWS_REGION', 'ap-northeast-2')

# 로컬 경로
DATA_DIR = Path(__file__).parent.parent / 'data'
EMBEDDINGS_DIR = DATA_DIR / 'embeddings'
INDEX_DIR = DATA_DIR / 'index'
INDEX_DIR.mkdir(parents=True, exist_ok=True)


class FAISSIndexBuilder:
    """FAISS 인덱스 빌더"""

    def __init__(self, bucket_name: str):
        self.s3 = boto3.client('s3', region_name=AWS_REGION)
        self.bucket = bucket_name

    def load_embeddings(self) -> tuple:
        """임베딩 및 메타데이터 로드"""
        print(f"📂 Loading embeddings from {EMBEDDINGS_DIR}")

        # 임베딩 로드
        embeddings_file = EMBEDDINGS_DIR / 'embeddings.npy'
        if not embeddings_file.exists():
            raise FileNotFoundError(
                f"Embeddings file not found: {embeddings_file}\n"
                "Please run 03_generate_embeddings.py first."
            )

        embeddings = np.load(embeddings_file)
        print(f"✓ Loaded embeddings: {embeddings.shape}")

        # 메타데이터 로드
        metadata_file = EMBEDDINGS_DIR / 'metadata.json'
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        print(f"✓ Loaded metadata for {len(metadata['chunks'])} chunks")

        return embeddings, metadata

    def build_index(self, embeddings: np.ndarray, index_type: str = 'flat') -> faiss.Index:
        """
        FAISS 인덱스 구축

        Args:
            embeddings: 임베딩 배열 (N x D)
            index_type: 인덱스 타입
                - 'flat': IndexFlatL2 (정확, 작은 데이터셋)
                - 'ivf': IndexIVFFlat (빠름, 큰 데이터셋)
                - 'hnsw': IndexHNSWFlat (매우 빠름, 메모리 많이 사용)

        Returns:
            FAISS 인덱스
        """
        dimension = embeddings.shape[1]
        n_vectors = embeddings.shape[0]

        print(f"\n🏗️ Building FAISS index...")
        print(f"  Type: {index_type}")
        print(f"  Dimension: {dimension}")
        print(f"  Vectors: {n_vectors:,}")

        if index_type == 'flat':
            # 정확한 검색 (L2 거리)
            index = faiss.IndexFlatL2(dimension)

        elif index_type == 'ivf':
            # IVF (Inverted File Index) - 빠른 근사 검색
            # nlist: 클러스터 수 (sqrt(N)이 일반적)
            nlist = min(int(np.sqrt(n_vectors)), 100)
            quantizer = faiss.IndexFlatL2(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist)

            # 학습 필요
            print(f"  Training IVF index with {nlist} clusters...")
            index.train(embeddings)

        elif index_type == 'hnsw':
            # HNSW (Hierarchical Navigable Small World) - 매우 빠름
            M = 32  # 연결 수
            index = faiss.IndexHNSWFlat(dimension, M)

        else:
            raise ValueError(f"Unknown index type: {index_type}")

        # 벡터 추가
        print(f"  Adding {n_vectors:,} vectors to index...")
        index.add(embeddings)

        print(f"✓ Index built successfully")
        print(f"  Total vectors in index: {index.ntotal:,}")

        return index

    def test_index(self, index: faiss.Index, embeddings: np.ndarray, metadata: Dict):
        """인덱스 테스트"""
        print(f"\n🧪 Testing index...")

        # 첫 번째 벡터로 검색 테스트
        test_vector = embeddings[0:1]
        k = 5  # top-5 검색

        distances, indices = index.search(test_vector, k)

        print(f"\nTest query: First document")
        print(f"Top {k} results:")
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0]), 1):
            chunk = metadata['chunks'][idx]
            print(f"\n  {i}. Score: {dist:.4f}")
            print(f"     File: {chunk['filename']}")
            print(f"     Chunk: {chunk['chunk_index'] + 1}/{chunk['total_chunks']}")
            print(f"     Text: {chunk['text'][:100]}...")

    def save_index(self, index: faiss.Index, metadata: Dict, save_to_s3: bool = True):
        """인덱스 및 메타데이터 저장"""
        # 로컬 저장
        index_file = INDEX_DIR / 'upnote.index'
        faiss.write_index(index, str(index_file))
        print(f"\n✓ Saved index to {index_file}")

        # 메타데이터도 인덱스 디렉토리에 복사
        metadata_file = INDEX_DIR / 'metadata.json'
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved metadata to {metadata_file}")

        # 인덱스 정보 저장
        index_info = {
            "created_at": datetime.now().isoformat(),
            "index_type": str(type(index)),
            "dimension": index.d,
            "total_vectors": index.ntotal,
            "is_trained": index.is_trained,
            "metric_type": index.metric_type,
            "index_file": "upnote.index",
            "metadata_file": "metadata.json"
        }

        info_file = INDEX_DIR / 'index_info.json'
        with open(info_file, 'w', encoding='utf-8') as f:
            json.dump(index_info, f, indent=2, ensure_ascii=False)
        print(f"✓ Saved index info to {info_file}")

        # S3 저장
        if save_to_s3:
            # 인덱스 업로드
            with open(index_file, 'rb') as f:
                self.s3.put_object(
                    Bucket=self.bucket,
                    Key='04-embeddings/upnote.index',
                    Body=f.read()
                )
            print(f"✓ Uploaded index to s3://{self.bucket}/04-embeddings/upnote.index")

            # index_info 업로드
            self.s3.put_object(
                Bucket=self.bucket,
                Key='04-embeddings/index_info.json',
                Body=json.dumps(index_info, indent=2, ensure_ascii=False).encode('utf-8'),
                ContentType='application/json'
            )

    def run(self, index_type: str = 'flat', save_to_s3: bool = True):
        """전체 파이프라인 실행"""
        print(f"\n🚀 Starting FAISS index building")
        print(f"{'='*60}\n")

        # 임베딩 로드
        embeddings, metadata = self.load_embeddings()

        # 인덱스 구축
        index = self.build_index(embeddings, index_type)

        # 테스트
        self.test_index(index, embeddings, metadata)

        # 저장
        self.save_index(index, metadata, save_to_s3)

        # 요약 출력
        self._print_summary(index, embeddings)

        print("\n✅ FAISS index building completed successfully!")

    def _print_summary(self, index: faiss.Index, embeddings: np.ndarray):
        """요약 출력"""
        print(f"\n{'='*60}")
        print("📊 INDEX SUMMARY")
        print(f"{'='*60}\n")

        print(f"Index type: {type(index).__name__}")
        print(f"Dimension: {index.d}")
        print(f"Total vectors: {index.ntotal:,}")
        print(f"Is trained: {index.is_trained}")

        # 파일 크기
        index_file = INDEX_DIR / 'upnote.index'
        if index_file.exists():
            size_mb = index_file.stat().st_size / 1024 / 1024
            print(f"Index file size: {size_mb:.2f} MB")

        print(f"\n{'='*60}\n")


def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(description='Build FAISS index from embeddings')
    parser.add_argument('--index-type', choices=['flat', 'ivf', 'hnsw'],
                        default='flat', help='FAISS index type')
    parser.add_argument('--no-s3', action='store_true',
                        help='Do not save to S3 (local only)')

    args = parser.parse_args()

    try:
        builder = FAISSIndexBuilder(S3_BUCKET)
        builder.run(index_type=args.index_type, save_to_s3=not args.no_s3)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
