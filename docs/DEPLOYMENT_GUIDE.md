# Deployment Guide

## Production Deployment

### System Requirements

- Python 3.9+
- 8GB RAM minimum
- PostgreSQL 12+

### Docker

```bash
docker build -t predictive-maintenance:latest .
docker run -d --name maintenance-api -p 8000:8000 predictive-maintenance:latest
```

### Monitoring

Monitor key metrics:
- Prediction latency (target: <100ms)
- Model accuracy drift
- API availability (target: 99.9%)

### Model Retraining

Retrain models monthly with new data.
