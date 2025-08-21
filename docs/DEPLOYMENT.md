# 🚀 Deployment Guide for Advanced LLM Chatbot with RAG

This guide covers deploying llm-rag-chatbot to various platforms.

## 📋 Prerequisites

- Python 3.8+
- Docker and Docker Compose
- Git
- 8GB+ RAM
- CUDA-compatible GPU (for AI/ML features)

## 🐳 Docker Deployment (Recommended)

### Quick Start
```bash
# Clone the repository
git clone https://github.com/siddhesh-amrale/llm-rag-chatbot.git
cd llm-rag-chatbot

# Build and run with Docker Compose
docker-compose up -d

# Check status
docker-compose ps

# View logs
docker-compose logs -f llm-rag-chatbot
```

### Custom Configuration
1. Copy environment template:
   ```bash
   cp .env.example .env
   ```

2. Edit `.env` file with your settings:
   ```env
   ENVIRONMENT=production
   LOG_LEVEL=INFO
   API_KEYS=your_api_keys_here
   DATABASE_URL=postgresql://user:pass@localhost:5432/llm-rag-chatbot
   REDIS_URL=redis://localhost:6379
   ```

3. Build and deploy:
   ```bash
   docker-compose -f docker-compose.yml up -d --build
   ```

## ☁️ Cloud Deployment

### AWS Deployment

#### Option 1: AWS EC2
```bash
# Launch EC2 instance (t3.medium or larger)
# Install Docker
sudo yum update -y
sudo yum install -y docker
sudo service docker start
sudo usermod -a -G docker ec2-user

# Clone and deploy
git clone https://github.com/siddhesh-amrale/llm-rag-chatbot.git
cd llm-rag-chatbot
docker-compose up -d
```

#### Option 2: AWS ECS
1. Create ECR repository
2. Build and push Docker image
3. Create ECS cluster and service
4. Configure load balancer

### Google Cloud Platform

#### Option 1: Compute Engine
```bash
# Create VM instance
gcloud compute instances create llm-rag-chatbot-vm \
    --zone=us-central1-a \
    --machine-type=e2-medium \
    --image-family=debian-11 \
    --image-project=debian-cloud

# Install Docker and deploy
gcloud compute ssh llm-rag-chatbot-vm
sudo apt-get update
sudo apt-get install -y docker.io docker-compose
sudo systemctl start docker
git clone https://github.com/siddhesh-amrale/llm-rag-chatbot.git
cd llm-rag-chatbot
sudo docker-compose up -d
```

#### Option 2: Cloud Run
```bash
# Build and deploy
gcloud builds submit --tag gcr.io/PROJECT_ID/llm-rag-chatbot
gcloud run deploy llm-rag-chatbot \
    --image gcr.io/PROJECT_ID/llm-rag-chatbot \
    --platform managed \
    --region us-central1 \
    --allow-unauthenticated
```

### Azure Deployment

#### Option 1: Azure VM
```bash
# Create VM and install Docker
az vm create --resource-group myResourceGroup \
    --name llm-rag-chatbot-vm \
    --image UbuntuLTS \
    --admin-username azureuser \
    --generate-ssh-keys

# SSH and deploy
ssh azureuser@<VM_IP>
sudo apt-get update
sudo apt-get install -y docker.io docker-compose
sudo systemctl start docker
git clone https://github.com/siddhesh-amrale/llm-rag-chatbot.git
cd llm-rag-chatbot
sudo docker-compose up -d
```

## 🚀 Production Deployment

### Environment Variables
```env
# Production settings
ENVIRONMENT=production
LOG_LEVEL=WARNING
DEBUG=false

# Security
SECRET_KEY=your_secret_key_here
ALLOWED_HOSTS=yourdomain.com,www.yourdomain.com

# Database
DATABASE_URL=postgresql://user:pass@host:5432/dbname
REDIS_URL=redis://host:6379

# External APIs
OPENAI_API_KEY=your_openai_key
ANTHROPIC_API_KEY=your_anthropic_key
```

### SSL/TLS Configuration
```nginx
server {
    listen 443 ssl;
    server_name yourdomain.com;
    
    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    
    location / {
        proxy_pass http://localhost:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

### Monitoring and Logging
```yaml
# Prometheus configuration
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'llm-rag-chatbot'
    static_configs:
      - targets: ['localhost:8000']
```

## 🔧 Troubleshooting

### Common Issues

1. **Port already in use**
   ```bash
   # Check what's using the port
   lsof -i :8000
   
   # Kill the process
   kill -9 <PID>
   ```

2. **Docker permission issues**
   ```bash
   # Add user to docker group
   sudo usermod -aG docker $USER
   newgrp docker
   ```

3. **Memory issues**
   ```bash
   # Check memory usage
   docker stats
   
   # Increase memory limits in docker-compose.yml
   ```

### Health Checks
```bash
# Check application health
curl http://localhost:8000/health

# Check Docker containers
docker-compose ps

# View logs
docker-compose logs llm-rag-chatbot
```

## 📊 Performance Optimization

### Scaling
```yaml
# docker-compose.yml with scaling
services:
  llm-rag-chatbot:
    deploy:
      replicas: 3
      resources:
        limits:
          memory: 2G
          cpus: '1.0'
```

### Load Balancing
```nginx
upstream llm-rag-chatbot {
    server localhost:8000;
    server localhost:8001;
    server localhost:8002;
}

server {
    listen 80;
    location / {
        proxy_pass http://llm-rag-chatbot;
    }
}
```

## 🔒 Security Considerations

1. **Environment Variables**: Never commit secrets to version control
2. **Network Security**: Use firewalls and VPCs
3. **Container Security**: Regularly update base images
4. **Access Control**: Implement proper authentication
5. **Monitoring**: Set up intrusion detection

## 📈 Monitoring and Maintenance

### Health Monitoring
- Application health checks
- Resource usage monitoring
- Error rate tracking
- Performance metrics

### Backup Strategy
- Database backups
- Configuration backups
- Log retention policies
- Disaster recovery plan

---

For more detailed information, see the main [README.md](README.md) file.
