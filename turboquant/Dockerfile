FROM vllm/vllm-openai:v0.18.0

# Install TurboQuant from source
COPY . /opt/turboquant
RUN pip install -e /opt/turboquant[vllm,triton]

# Default: run TQ-wrapped server
ENTRYPOINT ["python", "/opt/turboquant/scripts/run_tq_server.py"]
