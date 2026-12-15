SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

PYTHON ?= python3
AWS_PROFILE ?= 530615869953
AWS_REGION ?= us-west-2
AWS_ACCOUNT_ID ?= 530615869953
ECR_REGISTRY ?= $(AWS_ACCOUNT_ID).dkr.ecr.$(AWS_REGION).amazonaws.com
TRAINING_IMAGE_REPOSITORY ?= nova-training-images
TRAINING_IMAGE_TAG ?= cu130-torch2141-py312-ubuntu22.04
INFERENCE_IMAGE_REPOSITORY ?= nova-training-vllm
INFERENCE_IMAGE_TAG ?= v0.32.0
TRAINING_IMAGE = $(ECR_REGISTRY)/$(TRAINING_IMAGE_REPOSITORY):$(TRAINING_IMAGE_TAG)
INFERENCE_IMAGE = $(ECR_REGISTRY)/$(INFERENCE_IMAGE_REPOSITORY):$(INFERENCE_IMAGE_TAG)
CORPUS ?= artifacts/smoke-20261105/paired
RECIPE ?= training/training_scripts/recipes/HuggingFaceTB--SmolLM2-135M-raw-smoke.yaml
PROBES ?= artifacts/elemental-probes.jsonl

.PHONY: help aws-login-via-azure docker-login build-training-image push-training-image \
        build-inference-image push-inference-image build-vllm-base-docker-image \
        push-vllm-base-docker-image-ecr install test test-cpt audit-data generate-probes

help: ## Show common commands (AWS_REGION, AWS_PROFILE and image tags are overridable)
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-32s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

aws-login-via-azure: ## Log into AWS through Azure using Nova's GUI/Chrome SSO flow
	aws-azure-login --profile "$(AWS_PROFILE)" --mode gui --enable-chrome-seamless-sso

docker-login: ## Authenticate Docker to ECR in AWS_REGION
	aws ecr get-login-password --region "$(AWS_REGION)" --profile "$(AWS_PROFILE)" | docker login --username AWS --password-stdin "$(ECR_REGISTRY)"

build-training-image: ## Build Nova's training image using docker/training
	docker build --platform linux/amd64 --provenance=false --output oci-mediatypes=false,type=image -t "$(TRAINING_IMAGE)" docker/training

push-training-image: ## Push the training image to ECR (run docker-login first)
	docker push "$(TRAINING_IMAGE)"

build-inference-image: ## Build Nova's vLLM inference image using docker/inference
	docker build --platform linux/amd64 --provenance=false --output oci-mediatypes=false,type=image -t "$(INFERENCE_IMAGE)" docker/inference

push-inference-image: ## Push the inference image to ECR (run docker-login first)
	docker push "$(INFERENCE_IMAGE)" --platform linux/amd64

# Familiar Nova aliases.
build-vllm-base-docker-image: build-inference-image
push-vllm-base-docker-image-ecr: push-inference-image

install: ## Install local training/test and SageMaker notebook dependencies
	$(PYTHON) -m pip install -e '.[training,sagemaker,test]'

test: ## Run data, evaluation and CPT integration tests locally
	PYTHONPATH="src:training/training_scripts:tests:$(PYTHONPATH)" $(PYTHON) -m pytest -q

test-cpt: ## Run only the CPT workflow integration tests
	PYTHONPATH="src:training/training_scripts:tests:$(PYTHONPATH)" $(PYTHON) -m pytest tests/test_cpt_workflow.py -q

audit-data: ## Audit CORPUS using the training YAML selected by RECIPE
	PYTHONPATH="src:$(PYTHONPATH)" $(PYTHON) -m instruction_pretraining.audit --corpus "$(CORPUS)" --config "$(RECIPE)"

generate-probes: ## Write ElementalTask-inspired probes to PROBES
	PYTHONPATH="src:$(PYTHONPATH)" $(PYTHON) -m instruction_pretraining.elemental --output "$(PROBES)"
