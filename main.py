from src.pipeline import RAGPipeline

if __name__ == "__main__":
    urls = [
        "https://lilianweng.github.io/posts/2024-11-28-reward-hacking/",
        "https://lilianweng.github.io/posts/2024-07-07-hallucination/",
        "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/",
    ]

    pipeline = RAGPipeline(urls)
    pipeline.setup()
    pipeline.run("What does Lilian Weng say about types of reward hacking?")
