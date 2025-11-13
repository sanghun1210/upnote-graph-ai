#!/usr/bin/env python3
"""
임베딩 생성 스크립트

청크된 문서에서 벡터 임베딩을 생성합니다.
로컬 모델(sentence-transformers) 또는 AWS Bedrock을 사용합니다.
"""

import os
import sys
import json
import boto3
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime
import time

from dotenv import load_dotenv
load_dotenv()

# AWS 설정
S3_BUCKET = os.getenv('S3_BUCKET', 'upnote-knowledge-lake-767397789722')
AWS_REGION = os.getenv('AWS_REGION', 'ap-northeast-2')
BEDROCK_REGION = os.getenv('BEDROCK_REGION', 'us-east-1')
BEDROCK_MODEL_ID = os.getenv('BEDROCK_MODEL_ID', 'amazon.titan-embed-text-v2:0')

# 임베딩 모델 설정
EMBEDDING_MODEL = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')

# 로컬 경로
DATA_DIR = Path(__file__).parent.parent / 'data'
CHUNKS_DIR = DATA_DIR / 'chunks'
EMBEDDINGS_DIR = DATA_DIR / 'embeddings'
EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)


class EmbeddingGenerator:
    """임베딩 생성 클래스"""

    def __init__(self, bucket_name: str, use_bedrock: bool = False):
        self.s3 = boto3.client('s3', region_name=AWS_REGION)
        self.bucket = bucket_name
        self.use_bedrock = use_bedrock

        if use_bedrock:
            print(f"🔧 Using AWS Bedrock: {BEDROCK_MODEL_ID}")
            self.bedrock = boto3.client('bedrock-runtime', region_name=BEDROCK_REGION)
            self.embedding_dim = 1024  # Titan v2 dimension
        else:
            print(f"🔧 Using local model: {EMBEDDING_MODEL}")
            self._load_local_model()

    def _load_local_model(self):
        """로컬 sentence-transformers 모델 로드"""
        try:
            from sentence_transformers import SentenceTransformer
            print("Loading sentence-transformers model...")
            self.model = SentenceTransformer(EMBEDDING_MODEL)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            print(f"✓ Model loaded (dimension: {self.embedding_dim})")
        except ImportError:
            print("\n❌ Error: sentence-transformers not installed")
            print("Install with: pip install sentence-transformers")
            sys.exit(1)

    def generate_embedding_bedrock(self, text: str) -> np.ndarray:
        """Bedrock으로 임베딩 생성"""
        try:
            response = self.bedrock.invoke_model(
                modelId=BEDROCK_MODEL_ID,
                body=json.dumps({"inputText": text})
            )
            result = json.loads(response['body'].read())
            return np.array(result['embedding'], dtype=np.float32)
        except Exception as e:
            print(f"⚠ Bedrock error: {e}")
            # 에러 시 영 벡터 반환
            return np.zeros(self.embedding_dim, dtype=np.float32)

    def generate_embedding_local(self, text: str) -> np.ndarray:
        """로컬 모델로 임베딩 생성"""
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.astype(np.float32)
        except Exception as e:
            print(f"⚠ Local model error: {e}")
            return np.zeros(self.embedding_dim, dtype=np.float32)

    def generate_embedding(self, text: str) -> np.ndarray:
        """임베딩 생성 (방식에 따라 분기)"""
        if self.use_bedrock:
            return self.generate_embedding_bedrock(text)
        else:
            return self.generate_embedding_local(text)

    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        배치로 임베딩 생성

        Args:
            texts: 텍스트 리스트
            batch_size: 배치 크기

        Returns:
            임베딩 배열 (N x D)
        """
        if self.use_bedrock:
            # Bedrock은 배치 처리 안됨, 하나씩 처리
            embeddings = []
            for i, text in enumerate(texts):
                if (i + 1) % 10 == 0:
                    print(f"  Progress: {i + 1}/{len(texts)}")
                    time.sleep(0.1)  # Rate limiting

                embedding = self.generate_embedding(text)
                embeddings.append(embedding)

            return np.array(embeddings, dtype=np.float32)
        else:
            # 로컬 모델은 배치 처리 가능
            print(f"  Generating embeddings in batches of {batch_size}...")
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            return embeddings.astype(np.float32)

    def load_chunks(self) -> List[Dict]:
        """청크 로드"""
        print(f"📂 Loading chunks from {CHUNKS_DIR}")

        chunks_file = CHUNKS_DIR / 'chunks.json'
        if not chunks_file.exists():
            raise FileNotFoundError(
                f"Chunks file not found: {chunks_file}\n"
                "Please run 02_chunk_documents.py first."
            )

        with open(chunks_file, 'r', encoding='utf-8') as f:
            chunks = json.load(f)

        print(f"✓ Loaded {len(chunks)} chunks")
        return chunks

    def run(self, save_to_s3: bool = True, batch_size: int = 32) -> tuple:
        """전체 파이프라인 실행"""
        print(f"\n🚀 Starting embedding generation")
        print(f"{'='*60}\n")

        # 청크 로드
        chunks = self.load_chunks()

        # 텍스트 추출
        texts = [chunk['text'] for chunk in chunks]

        print(f"\nGenerating embeddings for {len(texts)} chunks...")
        start_time = time.time()

        # 임베딩 생성
        embeddings = self.generate_embeddings_batch(texts, batch_size)

        elapsed_time = time.time() - start_time
        print(f"✓ Generated {len(embeddings)} embeddings in {elapsed_time:.1f}s")
        print(f"  Dimension: {embeddings.shape[1]}")
        print(f"  Avg time per chunk: {elapsed_time/len(embeddings):.3f}s")

        # 저장
        self._save_embeddings(embeddings, chunks, save_to_s3)

        # 요약 출력
        self._print_summary(embeddings)

        return embeddings, chunks

    def _save_embeddings(self, embeddings: np.ndarray, chunks: List[Dict], save_to_s3: bool):
        """임베딩 저장"""
        # 로컬 저장
        embeddings_file = EMBEDDINGS_DIR / 'embeddings.npy'
        np.save(embeddings_file, embeddings)
        print(f"\n✓ Saved embeddings to {embeddings_file}")

        # 메타데이터 저장 (청크 정보 복사)
        metadata_file = EMBEDDINGS_DIR / 'metadata.json'
        metadata = {
            "generated_at": datetime.now().isoformat(),
            "embedding_model": BEDROCK_MODEL_ID if self.use_bedrock else EMBEDDING_MODEL,
            "embedding_dim": int(embeddings.shape[1]),
            "total_embeddings": len(embeddings),
            "use_bedrock": self.use_bedrock,
            "chunks": chunks
        }

        metadata_file.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding='utf-8'
        )
        print(f"✓ Saved metadata to {metadata_file}")

        # S3 저장
        if save_to_s3:
            # 임베딩 배열 업로드
            with open(embeddings_file, 'rb') as f:
                self.s3.put_object(
                    Bucket=self.bucket,
                    Key='04-embeddings/embeddings.npy',
                    Body=f.read()
                )
            print(f"✓ Uploaded embeddings to s3://{self.bucket}/04-embeddings/embeddings.npy")

            # 메타데이터 업로드
            self.s3.put_object(
                Bucket=self.bucket,
                Key='04-embeddings/metadata.json',
                Body=json.dumps(metadata, indent=2, ensure_ascii=False).encode('utf-8'),
                ContentType='application/json'
            )
            print(f"✓ Uploaded metadata to s3://{self.bucket}/04-embeddings/metadata.json")

    def _print_summary(self, embeddings: np.ndarray):
        """요약 출력"""
        print(f"\n{'='*60}")
        print("📊 EMBEDDING SUMMARY")
        print(f"{'='*60}\n")

        print(f"Total embeddings: {len(embeddings):,}")
        print(f"Embedding dimension: {embeddings.shape[1]}")
        print(f"Total size: {embeddings.nbytes / 1024 / 1024:.2f} MB")

        # 임베딩 통계
        print(f"\nEmbedding statistics:")
        print(f"  Mean: {embeddings.mean():.4f}")
        print(f"  Std: {embeddings.std():.4f}")
        print(f"  Min: {embeddings.min():.4f}")
        print(f"  Max: {embeddings.max():.4f}")

        print(f"\n{'='*60}\n")


def main():
    """메인 함수"""
    import argparse

    parser = argparse.ArgumentParser(description='Generate embeddings for chunks')
    parser.add_argument('--bedrock', action='store_true',
                        help='Use AWS Bedrock instead of local model')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for local model (ignored for Bedrock)')
    parser.add_argument('--no-s3', action='store_true',
                        help='Do not save to S3 (local only)')

    args = parser.parse_args()

    try:
        generator = EmbeddingGenerator(S3_BUCKET, use_bedrock=args.bedrock)
        generator.run(save_to_s3=not args.no_s3, batch_size=args.batch_size)

        print("✅ Embedding generation completed successfully!")

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
