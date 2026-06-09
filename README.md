# Local-AI-VRAM-Orchestrator
lightweight background service that monitors system resources (GPU utilization, available VRAM, RAM) in real-time. When a user sends a prompt, the orchestrator evaluates the current hardware load and dynamically decides whether to route the request to a local quantized model, offload it to a CPU, or queue it until resources free up.
