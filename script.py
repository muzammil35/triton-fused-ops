import modal

image = modal.Image.debian_slim(  # define dependencies
    python_version="3.11"
).uv_pip_install("torch==2.5.1", "numpy==2.1.3")

app = modal.App("example-torch-profiling", image=image)

@app.function(gpu="T4")  
def check():
    # Imports live inside the function: they only need to exist in the cloud container.
    import torch
    import triton

    print("torch:", torch.__version__)
    print("triton:", triton.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))


@app.local_entrypoint()
def main():
    check.remote()
