# LLM Inference on Kubernetes — Project Tracker
### gpu-llm-stack | github.com/srinivassarkar/gpu-llm-stack

---

## Project Overview

**Goal:** Deploy and operationalize a self-hosted LLM inference stack on GPU-backed
Kubernetes with full SRE treatment — metrics, SLOs, alerts, GitOps model lifecycle.

**Hardware:** Office server — GTX 1050 Ti (4GB VRAM), 16GB RAM, Ubuntu 20.04
**Cluster:** KIND (1 control plane, 2 workers)
**Timeline:** 4 weekends over 6–8 weeks

**The portfolio story:**
> "Treated an LLM inference service the same way I'd treat any production workload —
> GPU scheduling, custom observability, SLO-based alerting, GitOps model versioning,
> and documented runbooks. Built entirely on local Kubernetes with real infrastructure
> constraints."

---

## Status Dashboard

| Phase | Status | Started | Completed | Blog/Notes |
|-------|--------|---------|-----------|------------|
| Weekend 1: GPU + Ollama on KIND | ⬜ Not started | — | — | — |
| Weekend 2: Observability | ⬜ Not started | — | — | — |
| Weekend 3: SLOs + Alerting + Runbooks | ⬜ Not started | — | — | — |
| Weekend 4: GitOps Model Lifecycle | ⬜ Not started | — | — | — |
| Showcase: README + LinkedIn | ⬜ Not started | — | — | — |

---

## Weekend 1 — GPU Passthrough + Ollama Pod Running

### What you're solving
KIND runs in Docker. Docker doesn't expose the host GPU by default.
Getting a Kubernetes pod to actually use your 1050 Ti requires:
- nvidia-container-toolkit on the host
- KIND cluster configured for GPU device plugin
- nvidia-device-plugin DaemonSet inside the cluster
- Ollama Deployment with correct resource requests

### Deliverables (Definition of Done)
- [ ] `kubectl describe node` shows `nvidia.com/gpu: 1` as allocatable
- [ ] Ollama pod running, GPU visible inside the pod (`nvidia-smi` from exec)
- [ ] `ollama run phi3.5` works from inside the cluster
- [ ] `nvidia-smi` on host shows VRAM consumed by the Ollama pod process
- [ ] All manifests committed to GitHub under `k8s/ollama/`

### Key files you'll produce
```
gpu-llm-stack/
├── k8s/
│   ├── ollama/
│   │   ├── namespace.yaml
│   │   ├── deployment.yaml       # GPU resource limits, node selector
│   │   ├── service.yaml          # ClusterIP for internal access
│   │   └── configmap.yaml        # Ollama env vars, model config
│   └── nvidia-device-plugin/
│       └── daemonset.yaml
├── kind-config.yaml              # KIND cluster config with GPU support
└── scripts/
    └── setup-gpu-kind.sh         # Idempotent setup script
```

### Concepts you'll actually learn
- How Kubernetes device plugins work (not just GPU — same pattern for FPGAs, TPUs)
- Resource limits vs requests for non-standard resources
- Why `nvidia.com/gpu: 1` is a limit AND a request (GPU is not overcommittable)
- Container runtime GPU passthrough (nvidia-container-toolkit)

### What will break (prepare for it)
- KIND version vs nvidia-device-plugin version compatibility
- containerd vs docker runtime config for GPU
- CUDA version mismatch between host driver and container

### Show-off checkpoint
```bash
# This command working from your laptop via kubectl is Weekend 1 done:
kubectl exec -it -n llm-stack deploy/ollama -- ollama run phi3.5 "explain kubernetes resource limits"
# And nvidia-smi on host shows VRAM jump
```

---

## Weekend 2 — Custom Observability for Inference

### What you're solving
Ollama doesn't expose Prometheus metrics natively. You need to:
- Write or deploy a metrics exporter that scrapes Ollama's API
- Expose inference-specific metrics (not just CPU/memory)
- Wire into your existing Prometheus stack
- Build a Grafana dashboard that tells the inference story

### Deliverables (Definition of Done)
- [ ] Custom exporter running as sidecar or separate pod
- [ ] Prometheus scraping inference metrics
- [ ] Grafana dashboard with: tok/s, TTFT, VRAM%, request count, error rate
- [ ] Dashboard exported as JSON, committed to `grafana/dashboards/`
- [ ] `kubectl top` shows GPU pod resource usage

### Metrics to expose

| Metric name | Type | Description |
|-------------|------|-------------|
| `ollama_tokens_per_second` | Gauge | Current generation throughput |
| `ollama_time_to_first_token_seconds` | Histogram | TTFT distribution |
| `ollama_request_total` | Counter | Total inference requests |
| `ollama_request_errors_total` | Counter | Failed requests |
| `ollama_model_load_duration_seconds` | Gauge | Time to load model into VRAM |
| `ollama_vram_used_bytes` | Gauge | VRAM used (from nvidia-smi) |
| `ollama_vram_total_bytes` | Gauge | Total VRAM |
| `ollama_active_model` | Gauge/Label | Which model is currently loaded |

### Key files you'll produce
```
gpu-llm-stack/
├── exporter/
│   ├── ollama_exporter.py        # Python exporter hitting Ollama API
│   ├── Dockerfile
│   └── requirements.txt
├── k8s/
│   └── exporter/
│       ├── deployment.yaml
│       ├── service.yaml
│       └── servicemonitor.yaml   # Prometheus Operator scrape config
└── grafana/
    └── dashboards/
        └── llm-inference.json    # Exportable dashboard
```

### Concepts you'll actually learn
- Writing a custom Prometheus exporter (transferable to any system)
- Prometheus data model: counters vs gauges vs histograms
- ServiceMonitor pattern (Prometheus Operator)
- Grafana dashboard as code (JSON model, version controlled)

### Show-off checkpoint
Screenshot of Grafana showing real tok/s and VRAM% while a request is running.
This is your LinkedIn post image.

---

## Weekend 3 — SLOs, Alerting, and Runbooks

### What you're solving
Any service can run. An SRE-treated service has SLOs, burn rate alerts, and
documented response procedures. This is the weekend that separates your project
from every tutorial.

### Deliverables (Definition of Done)
- [ ] SLO document written and committed
- [ ] PrometheusRule for burn rate alerts deployed
- [ ] Alertmanager routing configured (even if just to a webhook/Slack)
- [ ] Loki capturing Ollama logs with structured queries
- [ ] 3 runbooks written: VRAM OOM, model hang, queue saturation
- [ ] KEDA ScaledObject deployed for request queue depth

### SLO Definitions (your starting point)

```yaml
# SLO 1: Availability
# 99% of requests return a response (not 5xx) over 7-day window
slo: 99%
error_budget: 1% = ~1.7 hours/week

# SLO 2: Latency — Time to First Token
# 95% of requests produce first token within 3 seconds
slo: p95 TTFT < 3s

# SLO 3: Throughput
# Sustained generation rate > 8 tok/s (p50) during active requests
slo: p50 tok/s > 8
```

### Burn rate alert logic
```
# Fast burn: consuming error budget 14x faster than allowed
# Fires if 2% of requests fail in last 1 hour
# (for 99% availability SLO)

alert: LLMHighErrorBurnRate
expr: |
  rate(ollama_request_errors_total[1h])
  / rate(ollama_request_total[1h]) > 0.02
for: 5m
```

### KEDA load shedding (the honest autoscaling)
Since you can't horizontally scale a single GPU, KEDA monitors queue depth
and rejects new requests when backlog exceeds threshold — instead of pretending
to scale:

```yaml
# When pending requests > 5, start returning 429s
# Better than silently queuing and degrading latency for all
scaleTargetRef: ollama
triggers:
  - type: prometheus
    metadata:
      query: ollama_request_queue_depth
      threshold: "5"
```

### Runbook structure (for each incident type)
```
## VRAM OOM — Ollama Pod Evicted

**Symptoms:** Pod in OOMKilled state, nvidia-smi shows 4096/4096 MiB
**Impact:** All inference requests failing
**SLO breach:** Yes — availability SLO burning fast

**Immediate response (< 5 min):**
1. kubectl rollout restart deploy/ollama -n llm-stack
2. Verify pod comes back: kubectl get pods -n llm-stack -w
3. Check which model was loaded: [Grafana link]

**Root cause investigation:**
- Was context window too large? Check ollama_context_tokens metric
- Was another pod also requesting GPU? kubectl describe node | grep nvidia

**Resolution:**
- If recurring: reduce num_ctx in model configmap
- If caused by concurrent requests: lower KEDA queue threshold
```

### Key files you'll produce
```
gpu-llm-stack/
├── slo/
│   └── inference-slos.md         # SLO definitions and error budgets
├── k8s/
│   ├── alerts/
│   │   └── prometheusrule.yaml   # Burn rate + symptom-based alerts
│   ├── keda/
│   │   └── scaledobject.yaml
│   └── loki/
│       └── logscrapeconfig.yaml
└── runbooks/
    ├── vram-oom.md
    ├── model-hang.md
    └── queue-saturation.md
```

### Show-off checkpoint
Fire a fake incident — hammer the endpoint with requests until queue saturates.
Screenshot the alert firing in Alertmanager. Screenshot the Loki query showing
the error logs. This is the demo that makes interviewers lean forward.

---

## Weekend 4 — GitOps Model Lifecycle via ArgoCD

### What you're solving
Right now, changing which model runs means SSH → kubectl exec → ollama pull.
Manual, unaudited, not reproducible. You already have ArgoCD — use it.

### Deliverables (Definition of Done)
- [ ] Model config in Helm values (model name, quantization, context size)
- [ ] ArgoCD Application watching the repo
- [ ] Changing values.yaml → ArgoCD syncs → new model loads automatically
- [ ] Old model unloaded, new model verified via health check
- [ ] Sync history in ArgoCD shows model "deployment" history
- [ ] Pre-sync hook runs a model validation before promoting

### The design

```
GitHub repo (values.yaml)
    │
    │  model: phi3.5
    │  quantization: Q4_K_M
    │  context_size: 4096
    │
    ▼
ArgoCD detects diff
    │
    ▼
Helm template renders new ConfigMap + triggers rollout
    │
    ▼
Ollama init container: ollama pull <new-model>
    │
    ▼
Health check: POST /api/generate with test prompt
    │
    ├─ Pass → ArgoCD marks sync Healthy
    └─ Fail → ArgoCD marks Degraded, previous version remains
```

### The canary angle
Deploy a second Ollama instance with the new model. Run your eval script
(10 test prompts, check response quality). If pass rate > 80%, patch the
main service selector to point to new instance. If fail, ArgoCD rolls back.

### Key files you'll produce
```
gpu-llm-stack/
├── helm/
│   └── ollama-stack/
│       ├── Chart.yaml
│       ├── values.yaml           # THE config file — model lives here
│       └── templates/
│           ├── deployment.yaml
│           ├── configmap.yaml
│           └── hooks/
│               └── pre-sync-eval.yaml
├── argocd/
│   └── application.yaml
└── scripts/
    └── model-eval.py             # 10 test prompts, pass/fail scoring
```

### Concepts you'll actually learn
- Helm as configuration management (not just deployment)
- ArgoCD sync hooks (pre-sync, post-sync, sync-wave)
- Health checks as promotion gates
- GitOps audit trail for non-code artifacts (model configs)

### Show-off checkpoint
Record a screen capture: edit values.yaml in GitHub UI → ArgoCD detects change
→ new model loads → health check passes → sync marked Healthy. 90 seconds,
no SSH, fully auditable. That's the demo.

---

## Showcase — README and LinkedIn

### GitHub README structure
```markdown
# gpu-llm-stack

Self-hosted LLM inference on Kubernetes with full SRE treatment.

## Architecture
[diagram]

## What this covers
- GPU scheduling on Kubernetes (nvidia-device-plugin)
- Custom Prometheus exporter for inference metrics
- SLO-based alerting with burn rate calculation
- KEDA load shedding for single-GPU constraint
- GitOps model lifecycle management via ArgoCD

## Stack
KIND | Ollama | Prometheus | Grafana | Loki | KEDA | ArgoCD | Helm

## Runbooks
- [VRAM OOM](runbooks/vram-oom.md)
- [Model Hang](runbooks/model-hang.md)
- [Queue Saturation](runbooks/queue-saturation.md)

## SLOs
- Availability: 99% over 7-day window
- TTFT p95: < 3 seconds
- Throughput p50: > 8 tok/s

## Quick start
[steps to replicate on any Ubuntu server with NVIDIA GPU]
```

### LinkedIn post template (after Weekend 1)
```
Spent the weekend solving a problem I hadn't seen documented well:
getting a GPU-backed pod running in a local KIND cluster.

The challenge: KIND runs in Docker. Docker doesn't expose the host GPU.
Getting nvidia-device-plugin working and seeing "nvidia.com/gpu: 1"
as an allocatable resource in kubectl describe node took most of Saturday.

Once it worked — watching VRAM jump in nvidia-smi when kubectl exec
runs a model inside a pod — it clicked why GPU scheduling in Kubernetes
is a fundamentally different problem from CPU scheduling.

Building toward a full inference SRE stack:
✅ GPU passthrough to KIND pods
⬜ Custom Prometheus exporter for tok/s, TTFT, VRAM%
⬜ SLO-based alerting + runbooks
⬜ GitOps model lifecycle via ArgoCD

Repo: github.com/srinivassarkar/gpu-llm-stack
```

Post after each weekend. Not "I built X." Describe the problem, the obstacle,
what you learned. That's what gets engagement from the right people.

---

## How to Use This Tracker

Update the Status Dashboard table as you go.
When you're ready to start a weekend, come back and go deep on just that phase.
Don't read ahead into the next weekend — the learnings from Weekend 1 will
change how you approach Weekend 2.

**When you're ready for Weekend 1:**
> "Let's start Weekend 1 — nvidia-device-plugin in KIND."

That's the signal to go deep on exactly that, on your actual server,
with your actual KIND cluster.

---

*gpu-llm-stack project tracker | June 2026*
*Hardware: GTX 1050 Ti, 16GB RAM, Ubuntu 20.04, KIND cluster*
