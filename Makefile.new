REGISTRY   ?= local
IMAGE_TAG  ?= latest
BACKEND_IMAGE  = $(REGISTRY)/avchon-backend:$(IMAGE_TAG)
FRONTEND_IMAGE = $(REGISTRY)/avchon-frontend:$(IMAGE_TAG)
FUSION_IMAGE   = $(REGISTRY)/avchon-fusion:$(IMAGE_TAG)
# compiled into the browser bundle; /backend/api is routed by nginx / the ingress
NEXT_PUBLIC_API_BASE_URL ?= /backend/api

NAMESPACE   = respiratory-diagnostics

# ── Local dev ─────────────────────────────────────────────────────────────────

.PHONY: run
run:                          ## Run the root fusion API locally (no Docker, port 8002)
	uvicorn api:app --reload --port 8002

.PHONY: demo
demo:                         ## Run the CLI demo for all conditions
	python main.py demo

.PHONY: accuracy
accuracy:                     ## Print classifier accuracy report
	python main.py accuracy

.PHONY: install
install:                      ## Install Python dependencies
	uv sync   # root engine; backend: pip install -r backend/requirements.txt

# ── Docker ────────────────────────────────────────────────────────────────────

.PHONY: build
build: build-backend build-frontend ## Build the backend and frontend images

.PHONY: build-backend
build-backend:                ## Build the backend API image (trained audio models + PANNs)
	docker build -t $(BACKEND_IMAGE) backend/

.PHONY: build-frontend
build-frontend:               ## Build the Next.js frontend image
	docker build -f Dockerfile.frontend \
		--build-arg NEXT_PUBLIC_API_BASE_URL=$(NEXT_PUBLIC_API_BASE_URL) \
		-t $(FRONTEND_IMAGE) .

.PHONY: build-fusion
build-fusion:                 ## Build the root fusion-engine API image
	docker build -t $(FUSION_IMAGE) .

.PHONY: run-docker
run-docker:                   ## Run the backend container alone on port 8000
	docker run --rm -p 8000:8000 --read-only --tmpfs /tmp \
		-e LOG_LEVEL=debug --name avchon-backend $(BACKEND_IMAGE)

.PHONY: compose-up
compose-up:                   ## Start frontend + backend + nginx + prometheus + grafana
	docker compose up --build -d

.PHONY: compose-up-all
compose-up-all:               ## Same, plus the root fusion API (port 8002)
	docker compose --profile fusion up --build -d

.PHONY: compose-down
compose-down:                 ## Stop and remove containers
	docker compose --profile fusion down

.PHONY: compose-logs
compose-logs:                 ## Tail all container logs
	docker compose logs -f

.PHONY: push
push: build                   ## Push backend + frontend images to $(REGISTRY)
	docker push $(BACKEND_IMAGE)
	docker push $(FRONTEND_IMAGE)

# ── Kubernetes ────────────────────────────────────────────────────────────────

.PHONY: k8s-apply
k8s-apply:                    ## Apply all manifests via kustomize (images as in k8s/kustomization.yaml)
	kubectl apply -k k8s/

.PHONY: k8s-deploy
k8s-deploy: k8s-apply         ## Apply manifests and point deployments at $(REGISTRY) images
	kubectl -n $(NAMESPACE) set image deployment/resp-diag-api backend=$(BACKEND_IMAGE)
	kubectl -n $(NAMESPACE) set image deployment/resp-diag-frontend frontend=$(FRONTEND_IMAGE)
	kubectl -n $(NAMESPACE) rollout status deployment/resp-diag-api --timeout=10m
	kubectl -n $(NAMESPACE) rollout status deployment/resp-diag-frontend --timeout=5m

.PHONY: k8s-delete
k8s-delete:                   ## Delete all k8s resources
	kubectl delete -k k8s/

.PHONY: k8s-status
k8s-status:                   ## Show pod / service / hpa / ingress status
	@echo "=== Pods ==="
	kubectl get pods -n $(NAMESPACE) -o wide
	@echo "=== Services ==="
	kubectl get svc  -n $(NAMESPACE)
	@echo "=== HPA ==="
	kubectl get hpa  -n $(NAMESPACE)
	@echo "=== Ingress ==="
	kubectl get ingress -n $(NAMESPACE)

.PHONY: k8s-logs
k8s-logs:                     ## Stream backend logs
	kubectl logs -n $(NAMESPACE) -l app=resp-diag-api -f --tail=100

.PHONY: k8s-port-forward
k8s-port-forward:             ## Backend API on localhost:8080 (no ingress needed)
	kubectl port-forward -n $(NAMESPACE) svc/resp-diag-svc 8080:80

.PHONY: k8s-port-forward-web
k8s-port-forward-web:         ## Frontend on localhost:3000 (API calls need the ingress)
	kubectl port-forward -n $(NAMESPACE) svc/resp-diag-frontend-svc 3000:80

.PHONY: k8s-rollout
k8s-rollout:                  ## Rolling restart of both deployments (pick up new images)
	kubectl rollout restart deployment/resp-diag-api deployment/resp-diag-frontend -n $(NAMESPACE)
	kubectl rollout status  deployment/resp-diag-api -n $(NAMESPACE)

# ── Smoke tests ───────────────────────────────────────────────────────────────

API ?= http://localhost:8000

.PHONY: smoke-test
smoke-test:                   ## Check the backend API (API=http://localhost/backend through nginx)
	@echo "--- /health ---"
	curl -sf $(API)/health
	@echo "\n--- /models/status ---"
	curl -sf $(API)/models/status
	@echo "\n--- /api/diagnose (needs a recording: make smoke-test WAV=path/to/file.wav) ---"
	@if [ -n "$(WAV)" ]; then curl -sf -F "audio_file=@$(WAV)" $(API)/api/diagnose; else echo "skipped (no WAV)"; fi
	@echo

.PHONY: smoke-test-fusion
smoke-test-fusion:            ## Check the root fusion API (compose profile "fusion", port 8002)
	curl -sf http://localhost:8002/health
	@echo
	curl -sf -X POST http://localhost:8002/diagnose \
		-H "Content-Type: application/json" \
		-d '{"condition_hint": "pneumonia"}' | python -m json.tool

.PHONY: help
help:                         ## Show this help message
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
