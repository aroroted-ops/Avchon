REGISTRY   ?= localhost:5000
IMAGE_NAME ?= respiratory-diagnostics
IMAGE_TAG  ?= latest
FULL_IMAGE  = $(REGISTRY)/$(IMAGE_NAME):$(IMAGE_TAG)

NAMESPACE   = respiratory-diagnostics

# ── Local dev ─────────────────────────────────────────────────────────────────

.PHONY: run
run:                          ## Run the FastAPI server locally (no Docker)
	uvicorn api:app --reload --port 8000

.PHONY: demo
demo:                         ## Run the CLI demo for all conditions
	python main.py demo

.PHONY: accuracy
accuracy:                     ## Print classifier accuracy report
	python main.py accuracy

.PHONY: install
install:                      ## Install Python dependencies
	pip install -r requirements.txt

# ── Docker ────────────────────────────────────────────────────────────────────

.PHONY: build
build:                        ## Build the Docker image
	docker build -t $(IMAGE_NAME):$(IMAGE_TAG) -t $(FULL_IMAGE) .

.PHONY: run-docker
run-docker:                   ## Run the container locally on port 8000
	docker run --rm -p 8000:8000 \
		-e LOG_LEVEL=debug \
		--name resp-diag \
		$(IMAGE_NAME):$(IMAGE_TAG)

.PHONY: compose-up
compose-up:                   ## Start the full stack (API + nginx + prometheus + grafana)
	docker compose up --build -d

.PHONY: compose-down
compose-down:                 ## Stop and remove containers
	docker compose down

.PHONY: compose-logs
compose-logs:                 ## Tail all container logs
	docker compose logs -f

.PHONY: push
push: build                   ## Push image to registry
	docker push $(FULL_IMAGE)

# ── Kubernetes ────────────────────────────────────────────────────────────────

.PHONY: k8s-apply
k8s-apply:                    ## Apply all manifests via kustomize
	kubectl apply -k k8s/

.PHONY: k8s-delete
k8s-delete:                   ## Delete all k8s resources
	kubectl delete -k k8s/

.PHONY: k8s-status
k8s-status:                   ## Show pod / service / hpa status
	@echo "\n=== Pods ==="
	kubectl get pods -n $(NAMESPACE) -o wide
	@echo "\n=== Services ==="
	kubectl get svc  -n $(NAMESPACE)
	@echo "\n=== HPA ==="
	kubectl get hpa  -n $(NAMESPACE)
	@echo "\n=== Ingress ==="
	kubectl get ingress -n $(NAMESPACE)

.PHONY: k8s-logs
k8s-logs:                     ## Stream logs from the first running pod
	kubectl logs -n $(NAMESPACE) -l app=resp-diag-api -f --tail=100

.PHONY: k8s-port-forward
k8s-port-forward:             ## Forward cluster port 80 to localhost:8080
	kubectl port-forward -n $(NAMESPACE) svc/resp-diag-svc 8080:80

.PHONY: k8s-rollout
k8s-rollout:                  ## Trigger a rolling restart (pick up new image)
	kubectl rollout restart deployment/resp-diag-api -n $(NAMESPACE)
	kubectl rollout status  deployment/resp-diag-api -n $(NAMESPACE)

# ── Smoke tests ───────────────────────────────────────────────────────────────

.PHONY: smoke-test
smoke-test:                   ## Hit the local API and verify responses
	@echo "--- /health ---"
	curl -sf http://localhost:8000/health | python -m json.tool
	@echo "\n--- /ready ---"
	curl -sf http://localhost:8000/ready | python -m json.tool
	@echo "\n--- /conditions ---"
	curl -sf http://localhost:8000/conditions | python -m json.tool
	@echo "\n--- POST /diagnose (pneumonia) ---"
	curl -sf -X POST http://localhost:8000/diagnose \
		-H "Content-Type: application/json" \
		-d '{"condition_hint": "pneumonia"}' | python -m json.tool
	@echo "\n--- POST /diagnose (asthma) ---"
	curl -sf -X POST http://localhost:8000/diagnose \
		-H "Content-Type: application/json" \
		-d '{"condition_hint": "asthma"}' | python -m json.tool

.PHONY: help
help:                         ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2}'
