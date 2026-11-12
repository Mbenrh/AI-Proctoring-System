# AI Proctoring System — Project Context

## 1. Project Overview

AI Proctoring System is an independent, AI-powered computer vision application designed to support online examination monitoring.

Its purpose is to analyze visual observations during an examination, identify potential attention-related or suspicious events, and provide explainable indicators for human review.

The system is a supporting tool, NOT an autonomous cheating detector.

## 2. Main Objectives

- Capture webcam input with the user's permission.
- Detect and track faces.
- Estimate head pose and gaze-related indicators.
- Detect relevant objects and visual events.
- Analyze observations over time.
- Identify possible anomalies and generate explainable alerts.
- Provide monitoring results through a web interface.
- Support local execution on different team members' computers.

## 3. Technology Stack

### Computer Vision
- Python
- OpenCV
- MediaPipe
- YOLO
- PyTorch

### Backend
- Django
- Django REST Framework
- PostgreSQL

### Frontend
- React
- TypeScript
- Vite
- Tailwind CSS

### Deployment and Development
- Git and GitHub
- Docker
- Docker Compose
- Environment variables

## 4. Architecture

The application is divided into independent modules:

1. Vision: webcam processing and visual feature extraction.
2. Decision Engine: temporal analysis, event validation, confidence scoring and explainable alerts.
3. Backend: REST APIs, session management and persistence.
4. Frontend: webcam interface, monitoring dashboard and reports.
5. Datasets: research datasets and controlled evaluation samples.

The application must support CPU execution. GPU acceleration is optional.

## 5. Decision-Making Principles

- Looking away does not automatically mean cheating.
- Looking down does not automatically mean cheating.
- Blinking and normal head movements are not suspicious by themselves.
- A single detection must never establish academic misconduct.
- Multiple observations must be analyzed over time.
- Uncertain observations must be identified as uncertain.
- False positives must be evaluated explicitly.
- All final academic judgments remain under human control.

## 6. Development Principles

- Develop and test each module independently.
- Prefer pretrained models before considering custom training.
- Keep the vision pipeline independent of the backend.
- Keep the decision engine independent of specific computer vision models.
- Use reusable, documented components.
- Pin dependencies for reproducibility.
- Never commit secrets, credentials, recordings or private datasets.
- Provide clear local installation instructions for every teammate.

## 7. Evaluation Metrics

The system should be evaluated using:

- Precision
- Recall
- F1-score
- False-positive rate
- Inference latency
- Processing speed (FPS)
- Performance under CPU execution

Dataset splitting must avoid participant-level identity leakage.

## 8. Integration

This application is initially developed as a standalone project.

Integration with the existing student learning platform will happen through documented REST APIs after the standalone system is functional.

The two applications must not share their databases directly.

## 9. Development Roadmap

Phase 0: Repository and environment setup.

Phase 1: Webcam capture and face detection.

Phase 2: Head-pose and gaze-related observations.

Phase 3: Decision engine and temporal analysis.

Phase 4: Object detection.

Phase 5: Django API and PostgreSQL integration.

Phase 6: React monitoring interface.

Phase 7: Evaluation, testing and documentation.

Phase 8: Local team deployment and integration.

## 10. Project Status

Current status: Initial repository setup completed.

Next milestone: Establish the Python computer vision environment and implement the first webcam capture and face detection prototype.
