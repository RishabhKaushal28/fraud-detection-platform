# AegisGuard AI - Financial Fraud Detection & Risk Assessment Platform

B.Tech CSE Major Project (Phase II Implementation)

AegisGuard AI is an explainable, cost-aware, and conformal confidence fraud detection platform designed for credit card transaction auditing.

## Architecture & ML Pipeline
1. **Classifier**: 50-tree `ExtraTreesClassifier` trained on SMOTE-balanced training split.
2. **Probability Calibration**: Isotonic Regression calibrating raw tree ensemble probabilities.
3. **Bayes Minimum Risk Decision Rule**: Flags transactions when expected fraud loss exceeds manual investigation cost ($5.00).
4. **Mondrian Conformal Prediction**: Provides class-conditional finite-sample coverage guarantees (99.0% on legitimate, 90.0% on fraud).
5. **Local Explainability**: TreeExplainer SHAP computing feature attributions per transaction.
6. **Web Interface**: React / Vite frontend with Recharts visualization and instant file audit capabilities.

## API Endpoints
- `GET /` & `/api`: Service health and root discovery.
- `GET /health` & `/api/health`: Health status.
- `GET /metrics` & `/api/metrics`: Verified held-out test split evaluation metrics and policy comparisons.
- `GET /model-info` & `/api/model-info`: Model architecture, calibration parameters, and conformal quantiles.
- `GET /samples` & `/api/samples`: Pre-loaded test samples.
- `POST /predict` & `/api/predict`: Single-transaction inference with full SHAP local feature attributions.
- `POST /predict/batch` & `/api/predict/batch`: High-performance vectorized batch classification (up to 15,000 rows).
- `POST /predict/file` & `/api/predict/file`: Batch file auditor supporting CSV and JSON credit card transactions.

## Known Limitations & Security Considerations
1. **Authentication & Authorization**: API endpoints are currently unauthenticated to facilitate local demonstration and academic project evaluation. For production deployment, API keys or OAuth2/JWT bearer tokens must be implemented.
2. **Rate Limiting**: The platform does not currently enforce token-bucket or IP-based rate limiting on prediction endpoints. A reverse proxy (e.g. Nginx / Cloudflare) or `slowapi` Redis middleware is required prior to public cloud hosting.
3. **Feature Space Constraints**: The model strictly requires credit card transaction files containing `Time`, `Amount`, and `V1` through `V28` (PCA-anonymized features). Files lacking these columns are rejected with HTTP 422.
4. **Body Size Cap**: Requests are capped at 10 MB via Starlette middleware.
