"""네이티브와 Docker 이미지가 함께 쓰는 모델 패키지 버전."""

# 모델 서버가 쓰는 패키지와 고정한 버전 (Apple GPU · CPU에서 bge-m3 · d1-2B를 확인한 조합).
# d1-2B는 transformers 5.19 이상과 torchvision(그림 처리 코드를 불러올 때)이 있어야 한다.
MODEL_PACKAGES = (
    "torch==2.14.0",
    "torchvision==0.29.0",
    "transformers==5.20.2",
)
