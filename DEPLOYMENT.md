# Deploying Avchon (Docker and Kubernetes)

Three container images:

| Image | Dockerfile | What it runs | Port |
|---|---|---|---|
| `avchon-backend` | `backend/Dockerfile` | FastAPI backend with the trained lung-sound + cough models (PANNs weights baked in, checksum-verified), ffmpeg, video/sensor models | 8000 |
| `avchon-frontend` | `Dockerfile.frontend` | Next.js app (standalone server) | 3000 |
| `avchon-fusion` | `Dockerfile` | Root fusion-engine API (`api.py`), optional | 8000 |

All images run as a non-root user (UID 10001) and work with a read-only root
filesystem plus a writable `/tmp`.

> Research use only, not a medical device. See `backend/ml_models/weights/TRAINING_REPORT.md`.

## Docker Compose (local)

```bash
cp .env.example .env          # set GRAFANA_ADMIN_PASSWORD (and AI_GATEWAY_API_KEY if you use the AI assessment)
docker compose up --build -d  # or: make compose-up
```

| URL | Service |
|---|---|
| http://localhost | Web app via nginx (`/` -> frontend, `/backend/*` -> backend API) |
| http://localhost:8000/docs | Backend API directly |
| http://localhost:9090 | Prometheus (scrapes backend `/metrics`) |
| http://localhost:3001 | Grafana (user `admin`, Prometheus datasource pre-provisioned) |
| http://localhost:8002 | Fusion API, only with `docker compose --profile fusion up -d` |

Notes:

- **Use http://localhost, not :3000.** The frontend is built with
  `NEXT_PUBLIC_API_BASE_URL=/backend/api`, so the browser calls the backend
  on the same origin through nginx (no CORS needed). The value is compiled
  into the browser bundle: change it with `make build-frontend NEXT_PUBLIC_API_BASE_URL=...`.
- **First build downloads ~2 GB:** CPU-only TensorFlow and PyTorch, plus the
  358 MB PANNs weights. Use `INCLUDE_PANNS=0` in `.env` for a smaller backend
  that falls back to the log-mel models.
- **The backend needs ~1.5 GB RAM:** about 1.3 GB while scoring audio.
  Give Docker Desktop at least 4 GB.
- **Health checks:** `make smoke-test` checks the backend.
  `make smoke-test API=http://localhost/backend` checks it through nginx.

## Kubernetes

Manifests are in `k8s/` (kustomize). Namespace `respiratory-diagnostics`
enforces the *restricted* Pod Security Standard.

| Object | Purpose |
|---|---|
| `resp-diag-api` Deployment + `resp-diag-svc` Service | Backend, 2 replicas. Requests 0.5 CPU / 1.5 Gi, limits 2 CPU / 3 Gi. Startup, readiness and liveness probes on `/health`. Read-only root FS, `/tmp` emptyDir. |
| HPA `resp-diag-api` | 2–6 replicas at 70 % CPU; scale-down waits 5 min |
| `resp-diag-frontend` Deployment + `resp-diag-frontend-svc` Service | Next.js, 2 replicas |
| PodDisruptionBudgets | Keep at least one pod of each during node drains |
| Ingresses (ingress-nginx) | `/` -> frontend. `/backend/(api/…, health, docs, openapi.json, models/status)` -> backend with the prefix stripped. `/metrics` is not exposed. 50 MB uploads. |

### Deploy

> The `make` targets here are in `Makefile.new`. Rename it to `Makefile` first.

```bash
# 1. build and push images to a registry your cluster can pull from
make push REGISTRY=ghcr.io/<you> IMAGE_TAG=v1

# 2. optional: key for the AI assessment route
kubectl create namespace respiratory-diagnostics
kubectl -n respiratory-diagnostics create secret generic avchon-frontend-secrets \
  --from-literal=AI_GATEWAY_API_KEY=<key>

# 3. apply manifests and switch the deployments to your images
make k8s-deploy REGISTRY=ghcr.io/<you> IMAGE_TAG=v1
make k8s-status
```

Then point `avchon.local` (in `k8s/ingress.yaml`, change to your domain) at
the ingress controller. To use HTTPS, uncomment the `tls:` blocks; with
cert-manager, also add a `cert-manager.io/cluster-issuer` annotation.

Without a registry (minikube / kind / Docker Desktop Kubernetes), build
locally, load the images into the cluster (`minikube image load …` /
`kind load docker-image …`) and use `make k8s-apply`. The kustomization
defaults to `avchon-backend:latest` / `avchon-frontend:latest` with
`imagePullPolicy: IfNotPresent`.

For quick access without an ingress, use `make k8s-port-forward`, which
serves the backend at http://localhost:8080.

### Not included

- **The fusion API is not in `k8s/`.** It is a separate demo engine on synthetic data.
- **No NetworkPolicy.** Add one if your cluster enforces them. The backend
  needs ingress traffic from the ingress controller, and from Prometheus if
  you scrape it. Pods carry `prometheus.io/*` annotations.
- **No GPU.** Inference runs on CPU, at a few seconds per recording.
