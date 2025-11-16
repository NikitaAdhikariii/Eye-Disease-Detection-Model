#!/bin/bash

# Deployment Script for Eye Disease Detection System
# This script handles deployment to various cloud platforms

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
PROJECT_NAME="eye-disease-detection"
DOCKER_REGISTRY="your-registry.com"
VERSION=${1:-"latest"}
ENVIRONMENT=${2:-"development"}

echo -e "${BLUE}Starting deployment of Eye Disease Detection System${NC}"
echo -e "${BLUE}Version: ${VERSION}, Environment: ${ENVIRONMENT}${NC}"

# Function to print status
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    print_status "Checking prerequisites..."
    
    # Check if Docker is installed
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    # Check if kubectl is installed (for Kubernetes deployment)
    if ! command -v kubectl &> /dev/null; then
        print_warning "kubectl is not installed. Kubernetes deployment will be skipped."
    fi
    
    # Check if docker-compose is installed
    if ! command -v docker-compose &> /dev/null; then
        print_error "docker-compose is not installed. Please install docker-compose first."
        exit 1
    fi
    
    print_status "Prerequisites check completed."
}

# Build Docker images
build_images() {
    print_status "Building Docker images..."
    
    # Build main application image
    docker build -t ${PROJECT_NAME}:${VERSION} .
    docker tag ${PROJECT_NAME}:${VERSION} ${PROJECT_NAME}:latest
    
    # Build and tag for registry (if registry is specified)
    if [ ! -z "$DOCKER_REGISTRY" ] && [ "$DOCKER_REGISTRY" != "your-registry.com" ]; then
        docker tag ${PROJECT_NAME}:${VERSION} ${DOCKER_REGISTRY}/${PROJECT_NAME}:${VERSION}
        docker tag ${PROJECT_NAME}:${VERSION} ${DOCKER_REGISTRY}/${PROJECT_NAME}:latest
    fi
    
    print_status "Docker images built successfully."
}

# Run tests
run_tests() {
    print_status "Running tests..."
    
    # Run unit tests
    if command -v python &> /dev/null; then
        python -m pytest test_app.py -v --tb=short
        print_status "Unit tests completed."
    else
        print_warning "Python not found, skipping unit tests."
    fi
    
    # Run integration tests with Docker
    print_status "Running integration tests..."
    docker-compose -f docker-compose.yml -f docker-compose.test.yml up --build --abort-on-container-exit
    
    print_status "Tests completed."
}

# Deploy to Docker Compose
deploy_docker_compose() {
    print_status "Deploying with Docker Compose..."
    
    # Stop existing containers
    docker-compose down --remove-orphans
    
    # Start services
    docker-compose up -d
    
    # Wait for services to be ready
    print_status "Waiting for services to be ready..."
    sleep 30
    
    # Check health
    if curl -f http://localhost:5000/health > /dev/null 2>&1; then
        print_status "Application is healthy and running."
    else
        print_error "Application health check failed."
        exit 1
    fi
    
    print_status "Docker Compose deployment completed."
}

# Deploy to Kubernetes
deploy_kubernetes() {
    if ! command -v kubectl &> /dev/null; then
        print_warning "kubectl not found, skipping Kubernetes deployment."
        return
    fi
    
    print_status "Deploying to Kubernetes..."
    
    # Create namespace
    kubectl apply -f k8s/namespace.yaml
    
    # Apply configurations
    kubectl apply -f k8s/configmap.yaml
    kubectl apply -f k8s/postgres-deployment.yaml
    kubectl apply -f k8s/redis-deployment.yaml
    kubectl apply -f k8s/app-deployment.yaml
    kubectl apply -f k8s/ingress.yaml
    kubectl apply -f k8s/hpa.yaml
    kubectl apply -f k8s/monitoring.yaml
    
    # Wait for deployments
    print_status "Waiting for deployments to be ready..."
    kubectl wait --for=condition=available --timeout=300s deployment/postgres-deployment -n eye-disease-detection
    kubectl wait --for=condition=available --timeout=300s deployment/redis-deployment -n eye-disease-detection
    kubectl wait --for=condition=available --timeout=300s deployment/eye-disease-app-deployment -n eye-disease-detection
    
    print_status "Kubernetes deployment completed."
}

# Deploy to cloud platforms
deploy_aws() {
    print_status "Deploying to AWS..."
    
    # Check if AWS CLI is installed
    if ! command -v aws &> /dev/null; then
        print_error "AWS CLI is not installed. Please install AWS CLI first."
        exit 1
    fi
    
    # Push images to ECR (if configured)
    if [ ! -z "$AWS_ECR_REGISTRY" ]; then
        aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $AWS_ECR_REGISTRY
        docker push $AWS_ECR_REGISTRY/${PROJECT_NAME}:${VERSION}
    fi
    
    # Deploy using EKS (if configured)
    if [ ! -z "$AWS_EKS_CLUSTER" ]; then
        aws eks update-kubeconfig --region $AWS_REGION --name $AWS_EKS_CLUSTER
        deploy_kubernetes
    fi
    
    print_status "AWS deployment completed."
}

deploy_gcp() {
    print_status "Deploying to Google Cloud Platform..."
    
    # Check if gcloud CLI is installed
    if ! command -v gcloud &> /dev/null; then
        print_error "Google Cloud CLI is not installed. Please install gcloud CLI first."
        exit 1
    fi
    
    # Push images to GCR (if configured)
    if [ ! -z "$GCP_PROJECT_ID" ]; then
        gcloud auth configure-docker
        docker tag ${PROJECT_NAME}:${VERSION} gcr.io/${GCP_PROJECT_ID}/${PROJECT_NAME}:${VERSION}
        docker push gcr.io/${GCP_PROJECT_ID}/${PROJECT_NAME}:${VERSION}
    fi
    
    # Deploy using GKE (if configured)
    if [ ! -z "$GCP_GKE_CLUSTER" ]; then
        gcloud container clusters get-credentials $GCP_GKE_CLUSTER --zone $GCP_ZONE
        deploy_kubernetes
    fi
    
    print_status "GCP deployment completed."
}

deploy_azure() {
    print_status "Deploying to Microsoft Azure..."
    
    # Check if Azure CLI is installed
    if ! command -v az &> /dev/null; then
        print_error "Azure CLI is not installed. Please install Azure CLI first."
        exit 1
    fi
    
    # Push images to ACR (if configured)
    if [ ! -z "$AZURE_ACR_NAME" ]; then
        az acr login --name $AZURE_ACR_NAME
        docker tag ${PROJECT_NAME}:${VERSION} $AZURE_ACR_NAME.azurecr.io/${PROJECT_NAME}:${VERSION}
        docker push $AZURE_ACR_NAME.azurecr.io/${PROJECT_NAME}:${VERSION}
    fi
    
    # Deploy using AKS (if configured)
    if [ ! -z "$AZURE_AKS_CLUSTER" ]; then
        az aks get-credentials --resource-group $AZURE_RESOURCE_GROUP --name $AZURE_AKS_CLUSTER
        deploy_kubernetes
    fi
    
    print_status "Azure deployment completed."
}

# Setup monitoring
setup_monitoring() {
    print_status "Setting up monitoring..."
    
    # Start monitoring services
    docker-compose -f docker-compose.monitoring.yml up -d
    
    print_status "Monitoring setup completed."
    print_status "Prometheus: http://localhost:9090"
    print_status "Grafana: http://localhost:3000 (admin/admin)"
}

# Cleanup
cleanup() {
    print_status "Cleaning up..."
    
    # Remove unused Docker images
    docker image prune -f
    
    # Remove unused containers
    docker container prune -f
    
    print_status "Cleanup completed."
}

# Main deployment logic
main() {
    case $ENVIRONMENT in
        "development")
            check_prerequisites
            build_images
            run_tests
            deploy_docker_compose
            setup_monitoring
            ;;
        "staging")
            check_prerequisites
            build_images
            run_tests
            deploy_kubernetes
            setup_monitoring
            ;;
        "production")
            check_prerequisites
            build_images
            run_tests
            
            # Deploy to cloud based on configuration
            if [ ! -z "$CLOUD_PROVIDER" ]; then
                case $CLOUD_PROVIDER in
                    "aws")
                        deploy_aws
                        ;;
                    "gcp")
                        deploy_gcp
                        ;;
                    "azure")
                        deploy_azure
                        ;;
                    *)
                        print_error "Unknown cloud provider: $CLOUD_PROVIDER"
                        exit 1
                        ;;
                esac
            else
                deploy_kubernetes
            fi
            
            setup_monitoring
            ;;
        *)
            print_error "Unknown environment: $ENVIRONMENT"
            print_error "Supported environments: development, staging, production"
            exit 1
            ;;
    esac
    
    cleanup
    
    print_status "Deployment completed successfully!"
    print_status "Application URL: http://localhost:5000"
    print_status "Health Check: http://localhost:5000/health"
    print_status "Metrics: http://localhost:5000/metrics"
}

# Run main function
main "$@"
